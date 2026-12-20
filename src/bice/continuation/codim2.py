"""Codimension-2 continuation for equilibria (Fold, Hopf, and Branch Point curves) and singularity detection."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import scipy.sparse as sp

from bice.core.derivatives import FD_EPS_CENTRAL
from bice.core.types import Array, Matrix, RealArray

from .codim1 import (
    BifurcationPoint,
    _normalize_complex,
    _normalize_real,
    fold_test_function,
    hopf_test_function,
)
from .normal_forms import _d2f_real, compute_hopf_normal_form

if TYPE_CHECKING:
    from bice.core.continuation_problem import ContinuationProblemProtocol, ParameterLens
    from bice.core.problem import Problem

    type ProblemLike = Problem | ContinuationProblemProtocol
    type ParamSpec = str | ParameterLens | tuple[object, str]


Codim2Singularity = Literal["", "CP", "BT", "GH", "ZH", "HH"]


@dataclass
class Codim2Point:
    """
    A single point along a 2-parameter codimension-1 bifurcation curve.

    Attributes
    ----------
    u
        Equilibrium state vector.
    p1
        First free parameter value (solved as part of the augmented unknowns).
    p2
        Second free parameter value (continuation parameter).
    omega
        Hopf frequency ``omega`` (0.0 for Fold/BP curves).
    v, w
        Right and left nullvectors / Hopf eigenvectors.
    singularity
        Detected codim-2 singularity tag: ``""``, ``"CP"`` (Cusp),
        ``"BT"`` (Bogdanov-Takens), ``"GH"`` (Generalized Hopf / Bautin),
        ``"ZH"`` (Zero-Hopf), or ``"HH"`` (Hopf-Hopf).
    test_values
        Dictionary of monitored codim-2 test function values at this point.
    """

    u: Array
    p1: float
    p2: float
    omega: float
    v: Array
    w: Array
    singularity: Codim2Singularity = ""
    test_values: dict[str, float] = field(default_factory=dict)


@dataclass
class Codim2Branch:
    """Collection of points along a 2-parameter Fold (LP), Hopf (HP), or Branch Point (BP) curve."""

    kind: Literal["LP", "HP", "BP"]
    param1_name: str
    param2_name: str
    points: list[Codim2Point] = field(default_factory=list)

    def p1_vals(self) -> RealArray:
        """Return array of first parameter values along the curve."""
        return np.array([pt.p1 for pt in self.points], dtype=np.float64)

    def p2_vals(self) -> RealArray:
        """Return array of second parameter values along the curve."""
        return np.array([pt.p2 for pt in self.points], dtype=np.float64)

    def omega_vals(self) -> RealArray:
        """Return array of Hopf frequencies along the curve."""
        return np.array([pt.omega for pt in self.points], dtype=np.float64)

    def singularities(self) -> list[Codim2Point]:
        """Return all points where a codim-2 singularity was detected."""
        return [pt for pt in self.points if pt.singularity != ""]


def _make_param_accessor(problem: ProblemLike, spec: ParamSpec) -> tuple[str, Any, Any]:
    """
    Build ``(name, getter, setter)`` for a parameter spec on either Problem or ContinuationProblem.

    Supports parameter name ``str``, :class:`ParameterLens`, or legacy ``(obj, attr)`` tuple.
    """
    from bice.core.continuation_problem import AttributeParameterLens, ContinuationProblem, ParameterLens, _resolve_lens

    if isinstance(spec, tuple):
        obj, attr = spec
        lens: ParameterLens = AttributeParameterLens(attr, target=obj)
        return (
            lens.name,
            lambda: lens.get(obj),
            lambda val: lens.set(obj, float(val)),
        )

    if hasattr(problem, "params"):
        cp = cast(ContinuationProblem, problem)
        lens = _resolve_lens(cp.params, spec)

        def _get() -> float:
            return lens.get(cp.params)

        def _set(val: float) -> None:
            cp.params = lens.set(cp.params, float(val))

        return (lens.name, _get, _set)

    if isinstance(spec, ParameterLens):
        return (
            spec.name,
            lambda: spec.get(problem),
            lambda val: spec.set(problem, float(val)),
        )
    raise ValueError(f"Unsupported parameter specification '{spec}' for {type(problem).__name__}.")


def _count_noncritical_unstable(
    evals: Array,
    exclude_zero: bool = False,
    exclude_omega: float | None = None,
    real_tol: float = 1e-6,
    imag_tol: float = 1e-5,
) -> tuple[int, int]:
    """
    Count unstable real and unstable complex-conjugate eigenvalues, excluding known critical mode(s).

    Returns ``(n_unstable_real, n_unstable_complex)``.
    """
    remaining: list[complex] = [complex(ev) for ev in evals]
    if exclude_zero and remaining:
        idx0 = int(np.argmin([abs(ev) for ev in remaining]))
        if abs(remaining[idx0]) < 1e-2:
            remaining.pop(idx0)
    if exclude_omega is not None and len(remaining) >= 2:
        # Exclude the critical Hopf pair +-i * omega
        for target in (1j * exclude_omega, -1j * exclude_omega):
            if not remaining:
                break
            idx_h = int(np.argmin([abs(ev - target) for ev in remaining]))
            if abs(remaining[idx_h] - target) < 0.25 * max(1.0, abs(exclude_omega)):
                remaining.pop(idx_h)

    n_real = sum(1 for ev in remaining if ev.real > real_tol and abs(ev.imag) <= imag_tol)
    n_complex = sum(1 for ev in remaining if ev.real > real_tol and abs(ev.imag) > imag_tol)
    return n_real, n_complex


def _assemble_augmented_matrix(
    J: Matrix,
    B: np.ndarray,
    C: np.ndarray,
    D: np.ndarray,
) -> Matrix:
    """Assemble ``[[J, B], [C, D]]`` preserving sparsity if ``J`` is sparse."""
    N = J.shape[0]
    k = B.shape[1]
    if sp.issparse(J):
        J_csr = sp.csr_matrix(J, dtype=np.float64)
        top = sp.hstack((J_csr, sp.csr_matrix(B)), format="csr")
        bot = sp.hstack((sp.csr_matrix(C), sp.csr_matrix(D)), format="csr")
        return sp.vstack((top, bot), format="csr")
    mat = np.empty((N + k, N + k), dtype=np.float64)
    mat[:N, :N] = np.asarray(J, dtype=np.float64)
    mat[:N, N:] = B
    mat[N:, :N] = C
    mat[N:, N:] = D
    return mat


def continue_fold_curve(
    problem: ProblemLike,
    lp: BifurcationPoint,
    param1: ParamSpec,
    param2: ParamSpec,
    ds: float = 0.05,
    max_steps: int = 100,
    p1_lims: tuple[float, float] = (-1e9, 1e9),
    p2_lims: tuple[float, float] = (-1e9, 1e9),
    detect_codim2: bool = True,
    ds_max: float = 0.5,
) -> Codim2Branch:
    """
    Continue a Fold (Limit Point, LP) curve in two parameters ``(param1, param2)``.

    Uses the Govaerts minimally augmented ``(N + 1)``-dimensional system
    ``F(u, p1, p2) = 0, g_LP(u, p1, p2) = 0`` with O(1) adjoint Jacobian
    assembly, wrapped in pseudo-arclength continuation in ``param2``.

    Detects codimension-2 singularities along the Fold curve:
      - **CP** (Cusp): sign change in quadratic normal form coefficient ``w^T D^2F[v, v]``.
      - **BT** (Bogdanov-Takens): sign change in ``w^T M v`` (double zero eigenvalue).
      - **ZH** (Zero-Hopf): complex-conjugate eigenvalue pair crossing the imaginary axis.

    Parameters
    ----------
    problem
        Underlying continuation problem.
    lp
        Localized Fold :class:`BifurcationPoint` (starting point).
    param1
        First parameter (treated as an augmented unknown alongside ``u``).
    param2
        Second parameter (primary continuation parameter along the Fold curve).
    ds
        Initial pseudo-arclength step size (sign determines direction).
    max_steps
        Maximum number of continuation steps.
    p1_lims, p2_lims
        Parameter bounding box ``(min, max)`` stopping continuation when exceeded.
    detect_codim2
        Whether to evaluate codim-2 test functions (CP, BT, ZH) at each step.
    ds_max
        Maximum allowed continuation step size.

    Returns
    -------
    Codim2Branch
        Tracked 2-parameter Fold curve with any detected codim-2 singularities.
    """
    from bice.core.continuation_problem import ContinuationProblem, ParameterLens

    name1, get1, set1 = _make_param_accessor(problem, param1)
    name2, get2, set2 = _make_param_accessor(problem, param2)

    p1_orig, p2_orig = get1(), get2()
    u_orig = problem.u.copy()
    N = lp.u.size

    # Mutable border vectors refreshed after each accepted step
    state = {
        "c": _normalize_real(lp.v),
        "b": _normalize_real(lp.w),
        "v": _normalize_real(lp.v),
        "w": _normalize_real(lp.w),
    }

    def _eval_fold_at(u: Array, p1: float, p2: float) -> tuple[Array, Matrix, float, Array, Array]:
        set1(p1)
        set2(p2)
        F = np.asarray(problem.rhs(u), dtype=np.float64).ravel()
        J = problem.jacobian(u)
        g, v, w = fold_test_function(J, state["b"], state["c"])
        return F, J, g, v, w

    def aug_rhs(U: Array, p2: float) -> Array:
        u = U[:N]
        p1 = float(U[N])
        F, _, g, v, w = _eval_fold_at(u, p1, p2)
        state["v"] = v
        state["w"] = w
        return np.append(F, g)

    def aug_jac(U: Array, p2: float) -> Matrix:
        u = U[:N]
        p1 = float(U[N])
        _, J, _, v, w = _eval_fold_at(u, p1, p2)

        # F_{p1} and g_{p1}
        h1 = FD_EPS_CENTRAL * max(1.0, abs(p1))
        set2(p2)
        set1(p1 + h1)
        F_p1_p = np.asarray(problem.rhs(u), dtype=np.float64).ravel()
        J_p1_p = problem.jacobian(u)
        set1(p1 - h1)
        F_p1_m = np.asarray(problem.rhs(u), dtype=np.float64).ravel()
        J_p1_m = problem.jacobian(u)
        set1(p1)
        F_p1 = (F_p1_p - F_p1_m) / (2.0 * h1)
        g_p1 = -float(np.dot(w, np.asarray(J_p1_p.dot(v)) - np.asarray(J_p1_m.dot(v)))) / (2.0 * h1)

        # g_u via exact O(1) symmetry identity
        v_norm = float(np.linalg.norm(v))
        hu = 1e-6 * max(1.0, float(np.linalg.norm(u))) / max(v_norm, 1e-12)
        J_up = problem.jacobian(u + hu * v)
        J_um = problem.jacobian(u - hu * v)
        g_u = -(np.asarray(J_up.T.dot(w)) - np.asarray(J_um.T.dot(w))) / (2.0 * hu)

        B = F_p1.reshape((N, 1))
        C = np.asarray(g_u, dtype=np.float64).reshape((1, N))
        D = np.array([[g_p1]], dtype=np.float64)
        return _assemble_augmented_matrix(J, B, C, D)

    def aug_df_dp2(U: Array, p2: float) -> Array:
        u = U[:N]
        p1 = float(U[N])
        _, _, _, v, w = _eval_fold_at(u, p1, p2)
        h2 = FD_EPS_CENTRAL * max(1.0, abs(p2))
        set1(p1)
        set2(p2 + h2)
        F_p2_p = np.asarray(problem.rhs(u), dtype=np.float64).ravel()
        J_p2_p = problem.jacobian(u)
        set2(p2 - h2)
        F_p2_m = np.asarray(problem.rhs(u), dtype=np.float64).ravel()
        J_p2_m = problem.jacobian(u)
        set2(p2)
        F_p2 = (F_p2_p - F_p2_m) / (2.0 * h2)
        g_p2 = -float(np.dot(w, np.asarray(J_p2_p.dot(v)) - np.asarray(J_p2_m.dot(v)))) / (2.0 * h2)
        return np.append(F_p2, g_p2)

    p2_init = get2()
    U0 = np.append(np.asarray(lp.u, dtype=np.float64).ravel(), float(lp.p))

    aug_prob = ContinuationProblem(
        F=aug_rhs,
        u0=U0,
        params=p2_init,
        J=aug_jac,
        dFdp=aug_df_dp2,
    )
    aug_prob.settings.neigs = 0
    aug_prob.continuation_stepper.ds = ds
    if hasattr(aug_prob.continuation_stepper, "ds_max"):
        aug_prob.continuation_stepper.ds_max = ds_max

    branch = Codim2Branch(kind="LP", param1_name=name1, param2_name=name2)

    prev_cusp: float | None = None
    prev_bt: float | None = None
    prev_n_complex: int | None = None
    prev_v = _normalize_real(lp.v)

    def _record_point(u_cur: Array, p1_cur: float, p2_cur: float) -> None:
        nonlocal prev_cusp, prev_bt, prev_n_complex, prev_v
        set1(p1_cur)
        set2(p2_cur)
        J_cur = problem.jacobian(u_cur)
        M_cur = problem.mass_matrix()
        _, v_raw, w_raw = fold_test_function(J_cur, state["b"], state["c"])
        v_cur = _normalize_real(v_raw)
        w_cur = _normalize_real(w_raw)
        # Keep consistent nullvector orientation across steps for continuous test functions
        if float(np.dot(v_cur, prev_v)) < 0.0:
            v_cur = -v_cur
        if float(np.dot(w_cur, state["b"])) < 0.0:
            w_cur = -w_cur
        prev_v = v_cur.copy()

        # Refresh borders for next step
        state["c"] = v_cur.copy()
        state["b"] = w_cur.copy()

        sing: Codim2Singularity = ""
        tests: dict[str, float] = {}
        if detect_codim2:
            # Cusp test function: a1 = w^T D^2F[v, v]
            # Evaluate with active param temporarily aligned to p1 (since p2 is already set!)
            p_old_active = problem.get_continuation_parameter() if getattr(problem, "continuation_parameter_name", None) else None
            if hasattr(problem, "set_active_parameter") and isinstance(param1, (str, ParameterLens)):
                cast(ContinuationProblem, problem).set_active_parameter(param1)
            b20 = _d2f_real(problem, u_cur, p1_cur, v_cur, v_cur)
            if p_old_active is not None:
                set1(p1_cur)
            cusp_val = float(np.dot(w_cur, b20))
            bt_val = float(np.dot(w_cur, np.asarray(M_cur.dot(v_cur), dtype=np.float64)))
            tests["cusp"] = cusp_val
            tests["bt"] = bt_val

            evals, _ = problem.eigen_solver.solve(J_cur, M_cur, k=problem.settings.neigs)
            _, n_complex = _count_noncritical_unstable(evals, exclude_zero=True)
            tests["n_unstable_complex"] = float(n_complex)

            if prev_bt is not None and prev_bt * bt_val < 0.0:
                sing = "BT"
            elif prev_cusp is not None and prev_cusp * cusp_val < 0.0:
                sing = "CP"
            elif prev_n_complex is not None and abs(n_complex - prev_n_complex) >= 2:
                sing = "ZH"

            prev_cusp = cusp_val
            prev_bt = bt_val
            prev_n_complex = n_complex

        branch.points.append(
            Codim2Point(
                u=u_cur.copy(),
                p1=p1_cur,
                p2=p2_cur,
                omega=0.0,
                v=v_cur,
                w=w_cur,
                singularity=sing,
                test_values=tests,
            )
        )

    try:
        _record_point(U0[:N], float(U0[N]), p2_init)
        for _ in range(max_steps):
            try:
                aug_prob.continuation_step()
            except np.linalg.LinAlgError:
                break
            u_cur = aug_prob.u[:N].copy()
            p1_cur = float(aug_prob.u[N])
            p2_cur = aug_prob.get_continuation_parameter()
            _record_point(u_cur, p1_cur, p2_cur)
            if not (p1_lims[0] <= p1_cur <= p1_lims[1]) or not (p2_lims[0] <= p2_cur <= p2_lims[1]):
                break
    finally:
        set1(p1_orig)
        set2(p2_orig)
        problem.u = u_orig

    return branch


def continue_hopf_curve(
    problem: ProblemLike,
    hp: BifurcationPoint,
    param1: ParamSpec,
    param2: ParamSpec,
    ds: float = 0.05,
    max_steps: int = 100,
    p1_lims: tuple[float, float] = (-1e9, 1e9),
    p2_lims: tuple[float, float] = (-1e9, 1e9),
    detect_codim2: bool = True,
    bt_omega_tol: float = 0.05,
    ds_max: float = 0.5,
) -> Codim2Branch:
    """
    Continue a Hopf (HP) curve in two parameters ``(param1, param2)``.

    Uses the minimally augmented ``(N + 2)``-dimensional real system
    ``F(u, p1, p2) = 0, Re(g_HB) = 0, Im(g_HB) = 0`` in unknowns ``(u, p1, omega)``
    with continuation parameter ``param2``.

    Detects codimension-2 singularities along the Hopf curve:
      - **GH** (Generalized Hopf / Bautin): sign change in First Lyapunov Coefficient ``l_1``.
      - **BT** (Bogdanov-Takens): Hopf frequency ``omega`` approaching or crossing 0.
      - **ZH** (Zero-Hopf): real eigenvalue crossing 0 along the Hopf curve.
      - **HH** (Hopf-Hopf): second complex-conjugate pair crossing the imaginary axis.

    Parameters
    ----------
    problem
        Underlying continuation problem.
    hp
        Localized Hopf :class:`BifurcationPoint` (starting point).
    param1
        First free parameter (augmented unknown).
    param2
        Second free parameter (continuation parameter).
    ds
        Initial continuation step size.
    max_steps
        Maximum continuation steps.
    p1_lims, p2_lims
        Parameter bounding box.
    detect_codim2
        Whether to monitor GH, BT, ZH, and HH test functions along the curve.
    bt_omega_tol
        Threshold below which ``|omega|`` flags a Bogdanov-Takens (BT) point.
    ds_max
        Maximum step size.

    Returns
    -------
    Codim2Branch
        Tracked 2-parameter Hopf curve with detected codim-2 singularities.
    """
    from bice.core.continuation_problem import ContinuationProblem, ParameterLens

    name1, get1, set1 = _make_param_accessor(problem, param1)
    name2, get2, set2 = _make_param_accessor(problem, param2)

    p1_orig, p2_orig = get1(), get2()
    u_orig = problem.u.copy()
    N = hp.u.size

    state = {
        "c": _normalize_complex(hp.v),
        "b": _normalize_complex(hp.w),
        "v": _normalize_complex(hp.v),
        "w": _normalize_complex(hp.w),
    }

    def _eval_hopf_at(u: Array, p1: float, p2: float, omega: float) -> tuple[Array, Matrix, Matrix, complex, Array, Array]:
        set1(p1)
        set2(p2)
        F = np.asarray(problem.rhs(u), dtype=np.float64).ravel()
        J = problem.jacobian(u)
        M = problem.mass_matrix()
        g, v, w = hopf_test_function(J, M, omega, state["b"], state["c"])
        return F, J, M, g, v, w

    def aug_rhs(U: Array, p2: float) -> Array:
        u = U[:N]
        p1 = float(U[N])
        omega = float(U[N + 1])
        F, _, _, g, v, w = _eval_hopf_at(u, p1, p2, omega)
        state["v"] = v
        state["w"] = w
        return np.concatenate((F, [g.real, g.imag]))

    def aug_jac(U: Array, p2: float) -> Matrix:
        u = U[:N]
        p1 = float(U[N])
        omega = float(U[N + 1])
        _, J, M, _, v, w = _eval_hopf_at(u, p1, p2, omega)

        g_omega = 1j * complex(np.vdot(w, M.dot(v)))

        h1 = FD_EPS_CENTRAL * max(1.0, abs(p1))
        set2(p2)
        set1(p1 + h1)
        F_p1_p = np.asarray(problem.rhs(u), dtype=np.float64).ravel()
        J_p1_p = problem.jacobian(u)
        set1(p1 - h1)
        F_p1_m = np.asarray(problem.rhs(u), dtype=np.float64).ravel()
        J_p1_m = problem.jacobian(u)
        set1(p1)
        F_p1 = (F_p1_p - F_p1_m) / (2.0 * h1)
        dJdp1_v = (np.asarray(J_p1_p.dot(v.real)) - np.asarray(J_p1_m.dot(v.real))) / (2.0 * h1) + 1j * (
            np.asarray(J_p1_p.dot(v.imag)) - np.asarray(J_p1_m.dot(v.imag))
        ) / (2.0 * h1)
        g_p1 = -complex(np.vdot(w, dJdp1_v))

        w_conj = w.conj()
        v_r, v_i = v.real, v.imag
        u_scale = max(1.0, float(np.linalg.norm(u)))
        g_u = np.zeros(N, dtype=np.complex128)
        nr = float(np.linalg.norm(v_r))
        if nr > 1e-14:
            hr = 1e-6 * u_scale / nr
            J_rp = problem.jacobian(u + hr * v_r)
            J_rm = problem.jacobian(u - hr * v_r)
            g_u -= (np.asarray(J_rp.T.dot(w_conj)) - np.asarray(J_rm.T.dot(w_conj))) / (2.0 * hr)
        ni = float(np.linalg.norm(v_i))
        if ni > 1e-14:
            hi = 1e-6 * u_scale / ni
            J_ip = problem.jacobian(u + hi * v_i)
            J_im = problem.jacobian(u - hi * v_i)
            g_u -= 1j * (np.asarray(J_ip.T.dot(w_conj)) - np.asarray(J_im.T.dot(w_conj))) / (2.0 * hi)

        B = np.column_stack([F_p1, np.zeros(N, dtype=np.float64)])
        C = np.vstack([g_u.real, g_u.imag])
        D = np.array([[g_p1.real, g_omega.real], [g_p1.imag, g_omega.imag]], dtype=np.float64)
        return _assemble_augmented_matrix(J, B, C, D)

    def aug_df_dp2(U: Array, p2: float) -> Array:
        u = U[:N]
        p1 = float(U[N])
        omega = float(U[N + 1])
        _, _, _, _, v, w = _eval_hopf_at(u, p1, p2, omega)
        h2 = FD_EPS_CENTRAL * max(1.0, abs(p2))
        set1(p1)
        set2(p2 + h2)
        F_p2_p = np.asarray(problem.rhs(u), dtype=np.float64).ravel()
        J_p2_p = problem.jacobian(u)
        set2(p2 - h2)
        F_p2_m = np.asarray(problem.rhs(u), dtype=np.float64).ravel()
        J_p2_m = problem.jacobian(u)
        set2(p2)
        F_p2 = (F_p2_p - F_p2_m) / (2.0 * h2)
        dJdp2_v = (np.asarray(J_p2_p.dot(v.real)) - np.asarray(J_p2_m.dot(v.real))) / (2.0 * h2) + 1j * (
            np.asarray(J_p2_p.dot(v.imag)) - np.asarray(J_p2_m.dot(v.imag))
        ) / (2.0 * h2)
        g_p2 = -complex(np.vdot(w, dJdp2_v))
        return np.concatenate((F_p2, [g_p2.real, g_p2.imag]))

    p2_init = get2()
    U0 = np.concatenate((np.asarray(hp.u, dtype=np.float64).ravel(), [float(hp.p), float(hp.omega)]))

    aug_prob = ContinuationProblem(
        F=aug_rhs,
        u0=U0,
        params=p2_init,
        J=aug_jac,
        dFdp=aug_df_dp2,
    )
    aug_prob.settings.neigs = 0
    aug_prob.continuation_stepper.ds = ds
    if hasattr(aug_prob.continuation_stepper, "ds_max"):
        aug_prob.continuation_stepper.ds_max = ds_max

    branch = Codim2Branch(kind="HP", param1_name=name1, param2_name=name2)

    prev_l1: float | None = None
    prev_omega: float | None = None
    prev_n_real: int | None = None
    prev_n_complex: int | None = None

    def _record_point(u_cur: Array, p1_cur: float, p2_cur: float, omega_cur: float) -> bool:
        """Record point and return True if BT (omega -> 0) terminates the Hopf curve."""
        nonlocal prev_l1, prev_omega, prev_n_real, prev_n_complex
        set1(p1_cur)
        set2(p2_cur)
        J_cur = problem.jacobian(u_cur)
        M_cur = problem.mass_matrix()
        _, v_raw, w_raw = hopf_test_function(J_cur, M_cur, omega_cur, state["b"], state["c"])
        v_cur = _normalize_complex(v_raw)
        w_cur = _normalize_complex(w_raw)
        state["c"] = v_cur.copy()
        state["b"] = w_cur.copy()

        sing: Codim2Singularity = ""
        tests: dict[str, float] = {"omega": omega_cur}
        hit_bt = False

        if detect_codim2:
            if abs(omega_cur) <= bt_omega_tol or (prev_omega is not None and prev_omega * omega_cur <= 0.0):
                sing = "BT"
                hit_bt = True
            else:
                # Compute First Lyapunov Coefficient l1 for Bautin (GH) detection
                wMv = complex(np.vdot(w_cur, M_cur.dot(v_cur)))
                if abs(wMv) > 1e-10:
                    w_norm = np.asarray(w_cur / wMv.conjugate(), dtype=np.complex128)
                    hp_cur = BifurcationPoint(
                        kind="HP",
                        u=u_cur,
                        p=p1_cur,
                        omega=abs(omega_cur),
                        v=v_cur,
                        w=w_norm,
                        converged=True,
                        niterations=0,
                        residual_norm=0.0,
                    )
                    try:
                        if hasattr(problem, "set_active_parameter") and isinstance(param1, (str, ParameterLens)):
                            cast(ContinuationProblem, problem).set_active_parameter(param1)
                        nf = compute_hopf_normal_form(problem, hp_cur)
                        tests["l1"] = nf.l1
                        if prev_l1 is not None and prev_l1 * nf.l1 < 0.0:
                            sing = "GH"
                        prev_l1 = nf.l1
                    except (ValueError, np.linalg.LinAlgError):
                        pass

                evals, _ = problem.eigen_solver.solve(J_cur, M_cur, k=problem.settings.neigs)
                n_real, n_complex = _count_noncritical_unstable(evals, exclude_omega=abs(omega_cur))
                tests["n_unstable_real"] = float(n_real)
                tests["n_unstable_complex"] = float(n_complex)
                if sing == "":
                    if prev_n_real is not None and abs(n_real - prev_n_real) >= 1:
                        sing = "ZH"
                    elif prev_n_complex is not None and abs(n_complex - prev_n_complex) >= 2:
                        sing = "HH"
                prev_n_real = n_real
                prev_n_complex = n_complex

            prev_omega = omega_cur

        branch.points.append(
            Codim2Point(
                u=u_cur.copy(),
                p1=p1_cur,
                p2=p2_cur,
                omega=omega_cur,
                v=v_cur,
                w=w_cur,
                singularity=sing,
                test_values=tests,
            )
        )
        return hit_bt

    try:
        _record_point(U0[:N], float(U0[N]), p2_init, float(U0[N + 1]))
        for _ in range(max_steps):
            try:
                aug_prob.continuation_step()
            except np.linalg.LinAlgError:
                break
            u_cur = aug_prob.u[:N].copy()
            p1_cur = float(aug_prob.u[N])
            omega_cur = float(aug_prob.u[N + 1])
            p2_cur = aug_prob.get_continuation_parameter()
            hit_bt = _record_point(u_cur, p1_cur, p2_cur, omega_cur)
            if hit_bt:
                break
            if not (p1_lims[0] <= p1_cur <= p1_lims[1]) or not (p2_lims[0] <= p2_cur <= p2_lims[1]):
                break
    finally:
        set1(p1_orig)
        set2(p2_orig)
        problem.u = u_orig

    return branch


def continue_branch_point_curve(
    problem: ProblemLike,
    bp: BifurcationPoint,
    param1: ParamSpec,
    param2: ParamSpec,
    ds: float = 0.05,
    max_steps: int = 100,
    p1_lims: tuple[float, float] = (-1e9, 1e9),
    p2_lims: tuple[float, float] = (-1e9, 1e9),
    ds_max: float = 0.5,
) -> Codim2Branch:
    """
    Continue a Branch Point / Pitchfork (BP) curve in two parameters ``(param1, param2)``.

    Uses the Griewank-Reddien unfolded minimally augmented system in unknowns
    ``(u, p1, mu)`` with continuation parameter ``param2``::

        F(u, p1, p2) + mu * b = 0
        g_LP(u, p1, p2)       = 0
        w^T F_{p1}(u, p1, p2) = 0

    where ``mu == 0`` along a symmetric branch point curve.

    Parameters
    ----------
    problem
        Underlying continuation problem.
    bp
        Localized Branch Point :class:`BifurcationPoint`.
    param1
        First free parameter (augmented unknown).
    param2
        Second free parameter (continuation parameter).
    ds
        Initial continuation step size.
    max_steps
        Maximum steps.
    p1_lims, p2_lims
        Parameter bounding box.
    ds_max
        Maximum step size.

    Returns
    -------
    Codim2Branch
        Tracked 2-parameter Branch Point curve.
    """
    from bice.core.continuation_problem import ContinuationProblem

    name1, get1, set1 = _make_param_accessor(problem, param1)
    name2, get2, set2 = _make_param_accessor(problem, param2)

    p1_orig, p2_orig = get1(), get2()
    u_orig = problem.u.copy()
    N = bp.u.size

    c_vec = _normalize_real(bp.v)
    b_vec = _normalize_real(bp.w)

    def _f_p1(u: Array, p1: float, p2: float) -> Array:
        h1 = FD_EPS_CENTRAL * max(1.0, abs(p1))
        set2(p2)
        set1(p1 + h1)
        fp = np.asarray(problem.rhs(u), dtype=np.float64).ravel()
        set1(p1 - h1)
        fm = np.asarray(problem.rhs(u), dtype=np.float64).ravel()
        set1(p1)
        return cast(Array, (fp - fm) / (2.0 * h1))

    def aug_rhs(U: Array, p2: float) -> Array:
        u = U[:N]
        p1 = float(U[N])
        mu = float(U[N + 1])
        set1(p1)
        set2(p2)
        F = np.asarray(problem.rhs(u), dtype=np.float64).ravel()
        J = problem.jacobian(u)
        g, _, w = fold_test_function(J, b_vec, c_vec)
        F_p1 = _f_p1(u, p1, p2)
        h = float(np.dot(w, F_p1))
        return np.concatenate((F + mu * b_vec, [g, h]))

    p2_init = get2()
    U0 = np.concatenate((np.asarray(bp.u, dtype=np.float64).ravel(), [float(bp.p), 0.0]))

    aug_prob = ContinuationProblem(
        F=aug_rhs,
        u0=U0,
        params=p2_init,
    )
    aug_prob.settings.neigs = 0
    aug_prob.continuation_stepper.ds = ds
    if hasattr(aug_prob.continuation_stepper, "ds_max"):
        aug_prob.continuation_stepper.ds_max = ds_max

    branch = Codim2Branch(kind="BP", param1_name=name1, param2_name=name2)

    def _record_point(u_cur: Array, p1_cur: float, p2_cur: float, mu_cur: float) -> None:
        set1(p1_cur)
        set2(p2_cur)
        J_cur = problem.jacobian(u_cur)
        _, v_raw, w_raw = fold_test_function(J_cur, b_vec, c_vec)
        branch.points.append(
            Codim2Point(
                u=u_cur.copy(),
                p1=p1_cur,
                p2=p2_cur,
                omega=0.0,
                v=_normalize_real(v_raw),
                w=_normalize_real(w_raw),
                singularity="",
                test_values={"mu": mu_cur},
            )
        )

    try:
        _record_point(U0[:N], float(U0[N]), p2_init, 0.0)
        for _ in range(max_steps):
            try:
                aug_prob.continuation_step()
            except np.linalg.LinAlgError:
                break
            u_cur = aug_prob.u[:N].copy()
            p1_cur = float(aug_prob.u[N])
            mu_cur = float(aug_prob.u[N + 1])
            p2_cur = aug_prob.get_continuation_parameter()
            _record_point(u_cur, p1_cur, p2_cur, mu_cur)
            if not (p1_lims[0] <= p1_cur <= p1_lims[1]) or not (p2_lims[0] <= p2_cur <= p2_lims[1]):
                break
    finally:
        set1(p1_orig)
        set2(p2_orig)
        problem.u = u_orig

    return branch
