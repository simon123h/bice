"""Cycle bifurcation detection (LPC, PD, BPC, NS), branch switching, localization, and 2-parameter curves."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import scipy.optimize

from bice.core.types import Array, RealArray

from .codim1 import locate_fold
from .collocation import OrthogonalCollocationProblem

CycleBifurcationKind = Literal["", "LPC", "PD", "BPC", "NS"]


@dataclass(eq=False)
class CyclePoint:
    """A single point along a periodic orbit continuation branch."""

    U: Array
    T: float
    p: float
    norm: float
    multipliers: Array
    n_unstable: int
    tangent_p: float | None = None
    bifurcation: CycleBifurcationKind = ""
    critical_multiplier: complex | None = None


@dataclass
class CycleBranch:
    """Continuation branch of periodic orbits with Floquet stability and cycle bifurcations."""

    param_name: str
    points: list[CyclePoint] = field(default_factory=list)

    def p_vals(self) -> RealArray:
        """Return continuation parameter values along the branch."""
        return np.array([pt.p for pt in self.points], dtype=np.float64)

    def T_vals(self) -> RealArray:
        """Return periods along the branch."""
        return np.array([pt.T for pt in self.points], dtype=np.float64)

    def norm_vals(self) -> RealArray:
        """Return orbit norms along the branch."""
        return np.array([pt.norm for pt in self.points], dtype=np.float64)

    def bifurcations(self) -> list[CyclePoint]:
        """Return all points where a cycle bifurcation (LPC, PD, BPC, NS) was detected."""
        return [pt for pt in self.points if pt.bifurcation != ""]


@dataclass
class CycleBifurcationPoint:
    """Localized codimension-1 bifurcation of a periodic orbit (LPC, PD, or NS)."""

    kind: Literal["LPC", "PD", "NS"]
    U: Array
    T: float
    p: float
    multipliers: Array
    critical_multiplier: complex
    converged: bool


@dataclass
class CycleCodim2Point:
    """Single point on a 2-parameter cycle bifurcation curve (LPC, PD, or NS)."""

    U: Array
    T: float
    p1: float
    p2: float
    multipliers: Array


@dataclass
class CycleCodim2Branch:
    """Tracked 2-parameter curve of Fold of Cycles (LPC), Period-Doubling (PD), or Neimark-Sacker (NS)."""

    kind: Literal["LPC", "PD", "NS"]
    param1_name: str
    param2_name: str
    points: list[CycleCodim2Point] = field(default_factory=list)

    def p1_vals(self) -> RealArray:
        """Return first parameter values along the cycle bifurcation curve."""
        return np.array([pt.p1 for pt in self.points], dtype=np.float64)

    def p2_vals(self) -> RealArray:
        """Return second parameter values along the cycle bifurcation curve."""
        return np.array([pt.p2 for pt in self.points], dtype=np.float64)

    def T_vals(self) -> RealArray:
        """Return periods along the cycle bifurcation curve."""
        return np.array([pt.T for pt in self.points], dtype=np.float64)


def _strip_trivial_multiplier(multipliers: Array) -> list[complex]:
    """Remove the single trivial Floquet multiplier closest to +1.0 + 0j."""
    muls = [complex(m) for m in multipliers]
    if not muls:
        return []
    idx_triv = int(np.argmin([abs(m - 1.0) for m in muls]))
    muls.pop(idx_triv)
    return muls


def _count_unstable_floquet(
    multipliers: Array,
    tol: float = 1e-4,
    imag_tol: float = 1e-4,
) -> tuple[int, int, int]:
    """
    Count non-trivial unstable Floquet multipliers (|mu| > 1 + tol) by category.

    Returns ``(n_pos_real, n_neg_real, n_complex)``.
    """
    nontriv = _strip_trivial_multiplier(multipliers)
    n_pos = sum(1 for m in nontriv if abs(m) > 1.0 + tol and abs(m.imag) <= imag_tol and m.real > 0.0)
    n_neg = sum(1 for m in nontriv if abs(m) > 1.0 + tol and abs(m.imag) <= imag_tol and m.real < 0.0)
    n_cplx = sum(1 for m in nontriv if abs(m) > 1.0 + tol and abs(m.imag) > imag_tol)
    return n_pos, n_neg, n_cplx


def classify_cycle_bifurcation(
    prev_multipliers: Array,
    curr_multipliers: Array,
    prev_tangent_p: float | None = None,
    curr_tangent_p: float | None = None,
    tol: float = 1e-4,
) -> tuple[CycleBifurcationKind, complex | None]:
    """
    Detect and classify a codimension-1 cycle bifurcation between consecutive orbit points.

    Classifies:
      - ``"LPC"``: Fold / Limit Point of Cycles (positive real multiplier crosses +1 with tangent sign flip)
      - ``"BPC"``: Branch Point of Cycles (positive real multiplier crosses +1 without tangent flip)
      - ``"PD"``: Period-Doubling (negative real multiplier crosses -1)
      - ``"NS"``: Neimark-Sacker / Torus (complex-conjugate pair crosses the unit circle)

    Returns
    -------
    tuple[CycleBifurcationKind, complex | None]
        ``(kind, critical_multiplier)``.
    """
    p_pos, p_neg, p_cplx = _count_unstable_floquet(prev_multipliers, tol=tol)
    c_pos, c_neg, c_cplx = _count_unstable_floquet(curr_multipliers, tol=tol)
    tangent_flipped = bool(prev_tangent_p is not None and curr_tangent_p is not None and prev_tangent_p * curr_tangent_p < 0.0)
    nontriv_curr = _strip_trivial_multiplier(curr_multipliers)

    if abs(c_cplx - p_cplx) >= 2:
        cplx_cands = [m for m in nontriv_curr if abs(m.imag) > 1e-4]
        crit = min(cplx_cands, key=lambda m: abs(abs(m) - 1.0)) if cplx_cands else None
        return "NS", crit

    if abs(c_neg - p_neg) >= 1:
        neg_cands = [m for m in nontriv_curr if m.real < 0.0 and abs(m.imag) <= 1e-4]
        crit = min(neg_cands, key=lambda m: abs(m + 1.0)) if neg_cands else None
        return "PD", crit

    if abs(c_pos - p_pos) >= 1 or tangent_flipped:
        pos_cands = [m for m in nontriv_curr if m.real > 0.0 and abs(m.imag) <= 1e-4]
        crit = min(pos_cands, key=lambda m: abs(m - 1.0)) if pos_cands else complex(1.0)
        return ("LPC" if tangent_flipped else "BPC"), crit

    return "", None


def continue_periodic_orbit(
    coll: OrthogonalCollocationProblem,
    U0: Array,
    ds: float = 0.1,
    max_steps: int = 50,
    p_lims: tuple[float, float] = (-1e9, 1e9),
    adapt_every: int = 0,
    ds_max: float = 0.5,
    tol: float = 1e-9,
) -> CycleBranch:
    """
    Continue a periodic orbit branch with automatic Floquet stability and cycle bifurcation detection.

    Detects **LPC**, **PD**, **BPC**, and **NS** bifurcations along the branch.

    Parameters
    ----------
    coll
        :class:`OrthogonalCollocationProblem` defining the periodic orbit discretization.
    U0
        Initial converged (or near-converged) packed state ``[u_stages, T]``.
    ds
        Initial pseudo-arclength step size.
    max_steps
        Maximum continuation steps.
    p_lims
        Parameter stopping bounds ``(p_min, p_max)``.
    adapt_every
        If ``> 0``, call ``coll.adapt_mesh()`` every ``adapt_every`` steps.
    ds_max
        Maximum allowed continuation step size.
    tol
        Newton convergence tolerance for continuation steps.

    Returns
    -------
    CycleBranch
        Continuation branch of :class:`CyclePoint` objects with Floquet multipliers and bifurcations.
    """
    prob = coll.to_continuation_problem(U0)
    prob.continuation_stepper.ds = ds
    if hasattr(prob.continuation_stepper, "ds_max"):
        prob.continuation_stepper.ds_max = ds_max
    if hasattr(prob.continuation_stepper, "convergence_tolerance"):
        prob.continuation_stepper.convergence_tolerance = tol

    branch = CycleBranch(param_name=coll.lens.name)

    muls0 = coll.floquet_multipliers(prob.u, prob.params)
    n0 = sum(_count_unstable_floquet(muls0))
    branch.points.append(
        CyclePoint(
            U=prob.u.copy(),
            T=float(prob.u[-1]),
            p=prob.get_continuation_parameter(),
            norm=prob.norm(),
            multipliers=muls0,
            n_unstable=n0,
            tangent_p=None,
            bifurcation="",
        )
    )

    for step_idx in range(1, max_steps + 1):
        try:
            prob.continuation_step()
        except np.linalg.LinAlgError:
            break

        coll.update_phase_reference(prob.u)
        if adapt_every > 0 and step_idx % adapt_every == 0:
            U_adapted = coll.adapt_mesh(prob.u)
            prob.u = U_adapted
            prob.history.clear()

        p_cur = prob.get_continuation_parameter()
        muls_cur = coll.floquet_multipliers(prob.u, prob.params)
        n_cur = sum(_count_unstable_floquet(muls_cur))
        latest_t = getattr(prob.continuation_stepper, "latest_tangent", None)
        tp_cur = float(latest_t[-1]) if latest_t is not None and len(latest_t) > 0 else None

        prev_pt = branch.points[-1]
        bif_kind, crit_mul = classify_cycle_bifurcation(
            prev_pt.multipliers,
            muls_cur,
            prev_tangent_p=prev_pt.tangent_p,
            curr_tangent_p=tp_cur,
        )

        branch.points.append(
            CyclePoint(
                U=prob.u.copy(),
                T=float(prob.u[-1]),
                p=p_cur,
                norm=prob.norm(),
                multipliers=muls_cur,
                n_unstable=n_cur,
                tangent_p=tp_cur,
                bifurcation=bif_kind,
                critical_multiplier=crit_mul,
            )
        )

        if not (p_lims[0] <= p_cur <= p_lims[1]):
            break

    return branch


def switch_period_doubling(
    coll: OrthogonalCollocationProblem,
    U_pd: Array,
    p_pd: float,
    amplitude: float = 0.05,
    delta_p: float = 0.0,
    correct: bool = True,
) -> tuple[OrthogonalCollocationProblem, Array]:
    """
    Switch from a Period-Doubling (PD) bifurcation onto the period-2 orbit branch.

    Constructs a doubled collocation mesh (``2 * ntst`` intervals, period ``2 * T``),
    duplicates the base orbit, and adds the anti-periodic ``mu = -1`` Floquet
    eigenfunction ``[+amplitude * v_PD, -amplitude * v_PD]``.

    Parameters
    ----------
    coll
        Base :class:`OrthogonalCollocationProblem`.
    U_pd
        Packed state ``[u_stages, T]`` at (or near) the PD bifurcation.
    p_pd
        Parameter value at the PD bifurcation.
    amplitude
        Perturbation amplitude along the anti-periodic PD eigenfunction.
    delta_p
        Optional small parameter offset ``p_new = p_pd + delta_p`` into the
        period-2 side for immediate Newton correction.
    correct
        If True, refine the doubled orbit with Newton at ``p_pd + delta_p``.

    Returns
    -------
    tuple[OrthogonalCollocationProblem, Array]
        ``(coll_2, U_2)`` ready for period-2 orbit continuation.
    """
    p_obj = coll.lens.with_value(coll.params, p_pd)
    _, v_pd_cplx = coll.floquet_eigenfunction(U_pd, target_multiplier=-1.0, params=p_obj)
    v_pd = np.asarray(v_pd_cplx.real, dtype=np.float64)
    v_norm = float(np.linalg.norm(v_pd))
    if v_norm > 0.0:
        v_pd = v_pd / v_norm

    u_base = np.asarray(U_pd[:-1], dtype=np.float64).reshape((coll.ntst * coll.m, coll.N))
    T_base = float(U_pd[-1])

    # Scale perturbation relative to orbit amplitude
    orbit_scale = max(float(np.max(np.linalg.norm(u_base, axis=1))), 1.0)
    peak_v = max(float(np.max(np.linalg.norm(v_pd, axis=1))), 1e-12)
    pert = (amplitude * orbit_scale / peak_v) * v_pd

    # Two copies of base orbit with anti-periodic (+pert, -pert) eigenfunction
    u_doubled = np.vstack([u_base + pert, u_base - pert])
    T_doubled = 2.0 * T_base

    p_target = coll.lens.with_value(coll.params, p_pd + delta_p)
    coll_2 = OrthogonalCollocationProblem(
        F=coll.F,
        N=coll.N,
        params=p_target,
        param=coll.lens,
        ntst=2 * coll.ntst,
        m=coll.m,
        J=coll.J,
        M=coll.M,
        dFdp=coll.dFdp,
    )
    # Build doubled mesh preserving any non-uniformity of coll.mesh
    coll_2.mesh = np.concatenate([0.5 * coll.mesh[:-1], 0.5 + 0.5 * coll.mesh])
    U_2 = np.append(u_doubled.ravel(), T_doubled)
    coll_2.update_phase_reference(U_2)

    if correct:
        prob_2 = coll_2.to_continuation_problem(U_2)
        prob_2.newton_solver.convergence_tolerance = 1e-9
        prob_2.newton_solve()
        U_2 = prob_2.u.copy()
        coll_2.update_phase_reference(U_2)

    return coll_2, U_2


def switch_cycle_branch_point(
    coll: OrthogonalCollocationProblem,
    U_bpc: Array,
    p_bpc: float,
    amplitude: float = 0.05,
) -> Array:
    """
    Construct a perturbed periodic orbit off a Branch Point of Cycles (BPC).

    Extracts the non-trivial ``+1`` Floquet eigenfunction orthogonal to the
    phase tangent ``du/dtau`` and adds ``amplitude * v_BPC`` to ``U_bpc``.
    """
    p_obj = coll.lens.with_value(coll.params, p_bpc)
    props = coll.interval_propagators(U_bpc, params=p_obj)
    Phi = np.eye(coll.N, dtype=np.float64)
    for P in props:
        Phi = P @ Phi
    evals, evecs = np.linalg.eig(Phi)
    # Sort by closeness to +1.0; pick the SECOND closest (first is trivial phase tangent du/dtau)
    order = np.argsort(np.abs(evals - 1.0))
    idx_bpc = int(order[1]) if len(order) > 1 else int(order[0])
    v0 = np.asarray(evecs[:, idx_bpc].real, dtype=np.float64)
    v0 = v0 / max(float(np.linalg.norm(v0)), 1e-12)

    # Propagate v0 across mesh knots and broadcast linearly to stages
    u_stages = np.asarray(U_bpc[:-1], dtype=np.float64).reshape((coll.ntst, coll.m, coll.N)).copy()
    v_curr = v0.copy()
    for i in range(coll.ntst):
        v_next = props[i] @ v_curr
        for k in range(coll.m):
            w_k = float(coll.xi[k])
            u_stages[i, k] += amplitude * ((1.0 - w_k) * v_curr + w_k * v_next)
        v_curr = v_next
    return np.append(u_stages.ravel(), float(U_bpc[-1]))


def _pd_test_value(multipliers: Array) -> float:
    """Signed PD test function: ``mu_neg + 1.0`` for the real negative multiplier closest to -1."""
    nontriv = _strip_trivial_multiplier(multipliers)
    neg_real = [m.real for m in nontriv if abs(m.imag) < 1e-3 and m.real < 0.0]
    if not neg_real:
        # Fallback: real part of multiplier closest to -1
        closest = min(nontriv, key=lambda m: abs(m + 1.0))
        return float(closest.real + 1.0)
    best = min(neg_real, key=lambda r: abs(r + 1.0))
    return float(best + 1.0)


def _ns_test_value(multipliers: Array) -> float:
    """Signed NS test function: ``|mu|^2 - 1.0`` for the complex multiplier pair closest to unit circle."""
    nontriv = _strip_trivial_multiplier(multipliers)
    cplx = [m for m in nontriv if abs(m.imag) > 1e-4]
    if not cplx:
        closest = min(nontriv, key=lambda m: abs(abs(m) - 1.0))
        return float(abs(closest) ** 2 - 1.0)
    best = min(cplx, key=lambda m: abs(abs(m) - 1.0))
    return float(abs(best) ** 2 - 1.0)


def locate_cycle_bifurcation(
    coll: OrthogonalCollocationProblem,
    U_a: Array,
    p_a: float,
    kind: Literal["LPC", "PD", "NS"],
    p_b: float | None = None,
    tol: float = 1e-9,
) -> CycleBifurcationPoint:
    """
    Precisely locate a Fold of Cycles (LPC), Period-Doubling (PD), or Neimark-Sacker (NS) point.

    - For ``"LPC"``: applies Govaerts minimally augmented :func:`locate_fold` directly
      to the collocation BVP (quadratic convergence).
    - For ``"PD"`` / ``"NS"``: solves ``psi(p) = 0`` via Brent root-finding on
      bracket ``[p_a, p_b]`` (with Newton orbit correction at each evaluation),
      converging to machine precision.

    Parameters
    ----------
    coll
        :class:`OrthogonalCollocationProblem`.
    U_a
        Orbit state near the bifurcation (or at the left bracket endpoint ``p_a``).
    p_a
        Parameter value near the bifurcation (or left bracket endpoint).
    kind
        ``"LPC"``, ``"PD"``, or ``"NS"``.
    p_b
        Right bracket parameter value (required for ``"PD"`` and ``"NS"``).
    tol
        Convergence tolerance.

    Returns
    -------
    CycleBifurcationPoint
        Localized cycle bifurcation point and Floquet multipliers.
    """
    p_orig = coll.lens.get(coll.params)
    try:
        if kind == "LPC":
            coll.params = coll.lens.set(coll.params, p_a)
            prob = coll.to_continuation_problem(U_a)
            lp = locate_fold(prob, u0=U_a, p0=p_a, tol=tol)
            p_star = float(lp.p)
            U_star = lp.u.copy()
            p_obj = coll.lens.with_value(coll.params, p_star)
            muls = coll.floquet_multipliers(U_star, p_obj)
            return CycleBifurcationPoint(
                kind="LPC",
                U=U_star,
                T=float(U_star[-1]),
                p=p_star,
                multipliers=muls,
                critical_multiplier=complex(1.0),
                converged=lp.converged,
            )

        if p_b is None:
            raise ValueError(f"Bracket endpoint p_b is required for locate_cycle_bifurcation(kind='{kind}').")

        state_cache: dict[str, Any] = {"U": U_a.copy()}

        def solve_orbit_at(p_val: float) -> tuple[Array, Array]:
            p_obj = coll.lens.with_value(coll.params, p_val)
            coll.params = p_obj
            prob_loc = coll.to_continuation_problem(state_cache["U"])
            prob_loc.newton_solver.convergence_tolerance = min(tol * 0.1, 1e-10)
            prob_loc.newton_solve()
            U_sol = prob_loc.u.copy()
            state_cache["U"] = U_sol
            muls = coll.floquet_multipliers(U_sol, p_obj)
            return U_sol, muls

        def scalar_test(p_val: float) -> float:
            _, muls = solve_orbit_at(p_val)
            return _pd_test_value(muls) if kind == "PD" else _ns_test_value(muls)

        p_star = float(scipy.optimize.brentq(scalar_test, float(p_a), float(p_b), xtol=tol, rtol=tol))
        U_star, muls_star = solve_orbit_at(p_star)
        nontriv = _strip_trivial_multiplier(muls_star)
        if kind == "PD":
            crit = min(nontriv, key=lambda m: abs(m + 1.0)) if nontriv else complex(-1.0)
        else:
            cplx = [m for m in nontriv if abs(m.imag) > 1e-4]
            crit = min(cplx, key=lambda m: abs(abs(m) - 1.0)) if cplx else complex(1.0)

        return CycleBifurcationPoint(
            kind=kind,
            U=U_star,
            T=float(U_star[-1]),
            p=p_star,
            multipliers=muls_star,
            critical_multiplier=crit,
            converged=True,
        )
    finally:
        coll.params = coll.lens.set(coll.params, p_orig)


def continue_cycle_bifurcation_curve(
    coll: OrthogonalCollocationProblem,
    bif_pt: CycleBifurcationPoint,
    param1: str,
    param2: str,
    p2_steps: list[float] | RealArray,
    bracket_half_width: float = 0.2,
    tol: float = 1e-8,
) -> CycleCodim2Branch:
    """
    Track a 2-parameter cycle bifurcation curve (LPC, PD, or NS) across ``param2`` values.

    - For ``"LPC"``: tracks the Fold of Cycles curve in ``(param1, param2)`` using
      minimally augmented :func:`locate_fold` at each ``param2`` step with secant prediction.
    - For ``"PD"`` / ``"NS"``: tracks the exact ``mu = -1`` or ``|mu| = 1`` curve
      using secant prediction in ``param1`` and Brent root-finding on the exact
      periodic orbit manifold.

    Parameters
    ----------
    coll
        :class:`OrthogonalCollocationProblem` with mapping/ParameterSet ``params``.
    bif_pt
        Starting localized :class:`CycleBifurcationPoint`.
    param1
        First parameter name (solved at each point on the curve).
    param2
        Second parameter name (swept across ``p2_steps``).
    p2_steps
        Sequence of ``param2`` values along which to continue the curve.
    bracket_half_width
        Initial search half-width in ``param1`` around the secant predictor (for PD/NS).
    tol
        Convergence tolerance.

    Returns
    -------
    CycleCodim2Branch
        Tracked 2-parameter curve of LPC, PD, or NS points.
    """
    from bice.core.continuation_problem import _resolve_lens

    lens1 = _resolve_lens(coll.params, param1)
    lens2 = _resolve_lens(coll.params, param2)

    orig_params = coll.params.copy() if hasattr(coll.params, "copy") else coll.params
    orig_lens = coll.lens

    branch = CycleCodim2Branch(kind=bif_pt.kind, param1_name=lens1.name, param2_name=lens2.name)
    U_cur = bif_pt.U.copy()
    p1_cur = float(bif_pt.p)
    p2_cur = lens2.get(coll.params)
    branch.points.append(
        CycleCodim2Point(
            U=U_cur.copy(),
            T=float(U_cur[-1]),
            p1=p1_cur,
            p2=p2_cur,
            multipliers=bif_pt.multipliers.copy(),
        )
    )

    try:
        coll.lens = lens1
        for p2_next_raw in p2_steps:
            p2_next = float(p2_next_raw)
            # Linear secant predictor in p1 when >= 2 points exist
            if len(branch.points) >= 2:
                dp2_prev = branch.points[-1].p2 - branch.points[-2].p2
                if abs(dp2_prev) > 1e-12:
                    slope = (branch.points[-1].p1 - branch.points[-2].p1) / dp2_prev
                    p1_pred = p1_cur + slope * (p2_next - p2_cur)
                else:
                    p1_pred = p1_cur
            else:
                p1_pred = p1_cur

            coll.params = lens2.set(coll.params, p2_next)
            coll.params = lens1.set(coll.params, p1_pred)

            if bif_pt.kind == "LPC":
                loc = locate_cycle_bifurcation(coll, U_cur, p1_pred, kind="LPC", tol=tol)
            else:
                # Find sign-change bracket around p1_pred
                hw = bracket_half_width
                pa, pb = p1_pred - hw, p1_pred + hw

                def _eval_test(pv: float) -> float:
                    coll.params = lens1.set(coll.params, pv)
                    pr = coll.to_continuation_problem(U_cur)
                    pr.newton_solver.convergence_tolerance = min(tol * 0.1, 1e-10)
                    pr.newton_solve()
                    m = coll.floquet_multipliers(pr.u, coll.params)
                    return _pd_test_value(m) if bif_pt.kind == "PD" else _ns_test_value(m)

                fa, fb = _eval_test(pa), _eval_test(pb)
                while fa * fb > 0.0 and hw < 5.0:
                    hw *= 2.0
                    pa, pb = p1_pred - hw, p1_pred + hw
                    fa, fb = _eval_test(pa), _eval_test(pb)
                if fa * fb > 0.0:
                    break
                loc = locate_cycle_bifurcation(coll, U_cur, pa, kind=bif_pt.kind, p_b=pb, tol=tol)

            if not loc.converged:
                break
            U_cur = loc.U.copy()
            p1_cur = loc.p
            p2_cur = p2_next
            branch.points.append(
                CycleCodim2Point(
                    U=U_cur.copy(),
                    T=loc.T,
                    p1=p1_cur,
                    p2=p2_cur,
                    multipliers=loc.multipliers.copy(),
                )
            )
    finally:
        coll.params = orig_params
        coll.lens = orig_lens

    return branch
