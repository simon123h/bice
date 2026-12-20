"""Normal form computation and automatic branch switching (steady, equivariant BP, and Hopf)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, cast

import numpy as np
import scipy.linalg
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from bice.core.derivatives import FD_EPS_CENTRAL, directional_d2f, directional_d3f
from bice.core.solvers import BorderedLinearSolver, KellerBorderedLinearSolver
from bice.core.types import Array, Matrix

from .codim1 import BifurcationPoint, _as_dense, _eval_jacobian_at, _eval_rhs_at, _eval_state
from .timeperiodic import TimePeriodicOrbitHandler

if TYPE_CHECKING:
    from bice.core.continuation_problem import ContinuationProblemProtocol
    from bice.core.equation import Equation
    from bice.core.problem import Problem

    type ProblemLike = Problem | ContinuationProblemProtocol


@dataclass
class SteadyNormalForm:
    """
    1D Lyapunov-Schmidt / center-manifold normal form at a steady bifurcation.

    Attributes
    ----------
    kind
        Classified bifurcation type: ``"fold"``, ``"cusp"``, ``"transcritical"``,
        ``"supercritical_pitchfork"``, ``"subcritical_pitchfork"``, or ``"degenerate"``.
    a0
        Fold coefficient ``w^T F_p`` (non-zero at a fold, zero at a branch point).
    a1
        Quadratic coefficient ``w^T D^2F[v, v]``.
    a2
        Reduced cubic coefficient ``w^T (D^3F[v, v, v] + 3 D^2F[v, h_2])``.
    b11
        Parameter crossing derivative ``w^T (D_p(D_u F) v + D^2F[v, v_p])``.
    h2
        Quadratic center-manifold correction vector solving ``J h_2 = -D^2F[v, v] + a1 v``.
    vp
        Parameter tangent vector solving ``J v_p = -F_p + a0 v``.
    bp
        Associated localized :class:`BifurcationPoint`.
    """

    kind: Literal["fold", "cusp", "transcritical", "supercritical_pitchfork", "subcritical_pitchfork", "degenerate"]
    a0: float
    a1: float
    a2: float
    b11: float
    h2: Array
    vp: Array
    bp: BifurcationPoint


@dataclass
class NonSimpleNormalForm:
    """
    Reduced Algebraic Bifurcation Equations (ABE) for an m-dimensional kernel (m >= 2).

    Attributes
    ----------
    degree
        Leading polynomial degree of the ABE: ``2`` (quadratic, e.g. hexagons)
        or ``3`` (cubic, e.g. D4 rolls/squares).
    u0
        State vector at the bifurcation point.
    p0
        Parameter value at the bifurcation point.
    V
        Right kernel basis matrix of shape ``(N, m)``.
    W
        Dual left kernel basis matrix of shape ``(N, m)`` satisfying ``W^T V = I_m``.
    B
        Parameter-crossing matrix ``(m, m)``.
    Q
        Quadratic tensor ``(m, m, m)`` where ``Q[i, j, k] = w_i^T D^2F[v_j, v_k]``.
    C
        Reduced cubic tensor ``(m, m, m, m)`` (None when ``degree == 2``).
    vp
        Parameter response vector ``v_p`` orthogonal to ``W``.
    branches
        List of discovered bifurcating rays ``(alpha, delta_p_sign)`` where
        ``alpha`` solves the reduced ABE at ``delta_p = delta_p_sign``.
    """

    degree: Literal[2, 3]
    u0: Array
    p0: float
    V: np.ndarray
    W: np.ndarray
    B: np.ndarray
    Q: np.ndarray
    C: np.ndarray | None
    vp: Array
    branches: list[tuple[Array, float]]


@dataclass
class HopfNormalForm:
    """
    Kuznetsov normal form at a Hopf bifurcation point.

    Attributes
    ----------
    kind
        ``"supercritical"`` (``l1 < 0``), ``"subcritical"`` (``l1 > 0``), or ``"bautin"``.
    c1
        Complex Kuznetsov coefficient ``c_1(0)``.
    l1
        First Lyapunov coefficient ``l_1 = Re(c_1(0)) / omega``.
    lambda_prime
        Eigenvalue crossing derivative ``d(lambda)/dp`` at the Hopf point.
    h11
        Real quadratic harmonic correction solving ``J h_11 = -D^2F[v, conj(v)]``.
    h20
        Complex second harmonic correction solving ``(2 i omega M - J) h_20 = D^2F[v, v]``.
    hp
        Associated localized :class:`BifurcationPoint`.
    """

    kind: Literal["supercritical", "subcritical", "bautin"]
    c1: complex
    l1: float
    lambda_prime: complex
    h11: Array
    h20: Array
    hp: BifurcationPoint


@dataclass
class BranchSwitchGuess:
    """Predicted initial point ``(u, p)`` on a bifurcating steady branch."""

    u: Array
    p: float
    direction: Array


@dataclass
class HopfBranchGuess:
    """
    Predicted periodic orbit initial condition directly from a Hopf point.

    Attributes
    ----------
    orbit
        Discretized orbit array of shape ``(Nt, N)``.
    T
        Initial period ``2 * pi / omega``.
    p
        Predicted parameter value ``p_0 + delta_p`` using Hopf curvature.
    t
        Normalized time coordinates in ``[0, 1)``.
    handler
        Optional pre-initialized :class:`TimePeriodicOrbitHandler` (when an
        ``Equation`` was supplied).
    """

    orbit: Array
    T: float
    p: float
    t: Array
    handler: TimePeriodicOrbitHandler | None = None


def _d2f_real(problem: ProblemLike, u: Array, p: float, v1: Array, v2: Array) -> Array:
    """Evaluate real second directional derivative D^2 F(u, p)[v1, v2] (AD if available, else central FD)."""
    ad_backend = getattr(problem, "ad_backend", None)
    if ad_backend is not None and hasattr(ad_backend, "d2f"):
        p_orig = problem.get_continuation_parameter()
        try:
            problem.set_continuation_parameter(p)
            params = getattr(problem, "params", p)
            unwrapped = params.to_dict() if hasattr(params, "to_dict") else params
            return np.asarray(ad_backend.d2f(u, unwrapped, v1, v2), dtype=np.float64).ravel()
        finally:
            problem.set_continuation_parameter(p_orig)

    def f_at_p(x: Array) -> Array:
        return _eval_rhs_at(problem, x, p)

    return np.asarray(directional_d2f(f_at_p, u, v1, v2), dtype=np.float64).ravel()


def _d3f_real(problem: ProblemLike, u: Array, p: float, v1: Array, v2: Array, v3: Array) -> Array:
    """Evaluate real third directional derivative D^3 F(u, p)[v1, v2, v3] (AD if available, else central FD)."""
    ad_backend = getattr(problem, "ad_backend", None)
    if ad_backend is not None and hasattr(ad_backend, "d3f"):
        p_orig = problem.get_continuation_parameter()
        try:
            problem.set_continuation_parameter(p)
            params = getattr(problem, "params", p)
            unwrapped = params.to_dict() if hasattr(params, "to_dict") else params
            return np.asarray(ad_backend.d3f(u, unwrapped, v1, v2, v3), dtype=np.float64).ravel()
        finally:
            problem.set_continuation_parameter(p_orig)

    def f_at_p(x: Array) -> Array:
        return _eval_rhs_at(problem, x, p)

    return np.asarray(directional_d3f(f_at_p, u, v1, v2, v3), dtype=np.float64).ravel()


def _d2f_complex(problem: ProblemLike, u: Array, p: float, x: Array, y: Array) -> Array:
    """Evaluate complex bilinear derivative D^2 F(u, p)[x, y] for real F."""
    xr, xi = np.asarray(x.real, dtype=np.float64), np.asarray(x.imag, dtype=np.float64)
    yr, yi = np.asarray(y.real, dtype=np.float64), np.asarray(y.imag, dtype=np.float64)
    re: np.ndarray = np.zeros(u.size, dtype=np.float64)
    im: np.ndarray = np.zeros(u.size, dtype=np.float64)
    if float(np.linalg.norm(xr)) > 0 and float(np.linalg.norm(yr)) > 0:
        re = re + np.asarray(_d2f_real(problem, u, p, xr, yr), dtype=np.float64)
    if float(np.linalg.norm(xi)) > 0 and float(np.linalg.norm(yi)) > 0:
        re = re - np.asarray(_d2f_real(problem, u, p, xi, yi), dtype=np.float64)
    if float(np.linalg.norm(xr)) > 0 and float(np.linalg.norm(yi)) > 0:
        im = im + np.asarray(_d2f_real(problem, u, p, xr, yi), dtype=np.float64)
    if float(np.linalg.norm(xi)) > 0 and float(np.linalg.norm(yr)) > 0:
        im = im + np.asarray(_d2f_real(problem, u, p, xi, yr), dtype=np.float64)
    return cast(Array, re + 1j * im)


def _d3f_vv_vbar(problem: ProblemLike, u: Array, p: float, v: Array) -> Array:
    """Evaluate D^3 F(u, p)[v, v, conj(v)] in 4 real evaluations using (a+ib)^2(a-ib) = (a^2+b^2)(a+ib)."""
    vr = np.asarray(v.real, dtype=np.float64)
    vi = np.asarray(v.imag, dtype=np.float64)
    re = _d3f_real(problem, u, p, vr, vr, vr) + _d3f_real(problem, u, p, vr, vi, vi)
    im = _d3f_real(problem, u, p, vi, vi, vi) + _d3f_real(problem, u, p, vr, vr, vi)
    return cast(Array, re + 1j * im)


def compute_steady_normal_form(
    problem: ProblemLike,
    bp: BifurcationPoint,
    tol: float = 1e-4,
    bordered_solver: BorderedLinearSolver | None = None,
) -> SteadyNormalForm:
    """
    Compute the 1D Lyapunov-Schmidt normal form at a steady bifurcation point.

    Distinguishes Fold, Cusp, Transcritical, Supercritical Pitchfork, and
    Subcritical Pitchfork bifurcations, and computes center-manifold vectors
    ``h2`` and ``vp`` needed for exact branch switching.

    Parameters
    ----------
    problem
        Continuation problem.
    bp
        Localized steady :class:`BifurcationPoint` (``kind`` in ``{"LP", "BP"}``).
    tol
        Zero-threshold for classifying vanishing normal form coefficients.
    bordered_solver
        Optional bordered linear solver.

    Returns
    -------
    SteadyNormalForm
        Normal form coefficients, classification, and center-manifold vectors.
    """
    solver = bordered_solver if bordered_solver is not None else KellerBorderedLinearSolver()
    u0 = np.asarray(bp.u, dtype=np.float64).ravel()
    p0 = float(bp.p)
    v = np.asarray(bp.v.real, dtype=np.float64).ravel()
    v = v / np.linalg.norm(v)
    w = np.asarray(bp.w.real, dtype=np.float64).ravel()
    wv = float(np.dot(w, v))
    w = w / wv if abs(wv) > 1e-14 else w / np.linalg.norm(w)

    _, J, F_p, _ = _eval_state(problem, u0, p0)

    a0 = float(np.dot(w, F_p))
    b20 = _d2f_real(problem, u0, p0, v, v)
    a1 = float(np.dot(w, b20))

    # Solve projected systems:
    # [ J   v ] [ h2 ] = [ -b20 ]  => J h2 = -b20 + a1*v, w^T h2 = 0
    # [ w^T 0 ] [ g2 ]   [  0   ]
    h2, _ = solver.solve(J, v, w, 0.0, -b20, 0.0)
    vp, _ = solver.solve(J, v, w, 0.0, -F_p, 0.0)

    # b11 = w^T ( (dJ/dp) v + D^2F[v, vp] )
    h_p = FD_EPS_CENTRAL * max(1.0, abs(p0))
    J_pp = _eval_jacobian_at(problem, u0, p0 + h_p)
    J_pm = _eval_jacobian_at(problem, u0, p0 - h_p)
    dJdp_v = (np.asarray(J_pp.dot(v), dtype=np.float64) - np.asarray(J_pm.dot(v), dtype=np.float64)) / (2.0 * h_p)
    b_vp = _d2f_real(problem, u0, p0, v, vp) if float(np.linalg.norm(vp)) > 1e-14 else np.zeros_like(u0)
    b11 = float(np.dot(w, dJdp_v + b_vp))

    # Reduced cubic coefficient a2 = w^T ( D^3F[v, v, v] + 3 D^2F[v, h2] )
    c30 = _d3f_real(problem, u0, p0, v, v, v)
    b_vh2 = _d2f_real(problem, u0, p0, v, h2) if float(np.linalg.norm(h2)) > 1e-14 else np.zeros_like(u0)
    a2 = float(np.dot(w, c30 + 3.0 * b_vh2))

    # Classification
    kind: Literal["fold", "cusp", "transcritical", "supercritical_pitchfork", "subcritical_pitchfork", "degenerate"]
    if abs(a0) > tol:
        kind = "cusp" if abs(a1) <= tol else "fold"
    elif abs(a1) > tol:
        kind = "transcritical"
    elif abs(a2) > tol and abs(b11) > tol:
        # Reduced eq: b11 * dp * alpha + (a2 / 6) * alpha^3 = 0 => dp = -(a2 / (6*b11)) * alpha^2
        # Supercritical when bifurcated branch appears on the unstable side (a2 / b11 < 0)
        kind = "supercritical_pitchfork" if (a2 / b11) < 0.0 else "subcritical_pitchfork"
    else:
        kind = "degenerate"

    return SteadyNormalForm(
        kind=kind,
        a0=a0,
        a1=a1,
        a2=a2,
        b11=b11,
        h2=np.asarray(h2, dtype=np.float64),
        vp=np.asarray(vp, dtype=np.float64),
        bp=bp,
    )


def switch_steady_branch(
    problem: ProblemLike,
    nf: SteadyNormalForm,
    amplitude: float = 0.05,
    sign: float = 1.0,
    correct: bool = True,
) -> BranchSwitchGuess:
    """
    Construct a bifurcating branch predictor from a :class:`SteadyNormalForm` and optionally refine with Newton.

    Parameters
    ----------
    problem
        Continuation problem.
    nf
        Computed :class:`SteadyNormalForm` (transcritical or pitchfork).
    amplitude
        Perturbation amplitude ``alpha > 0`` along the kernel eigenvector.
    sign
        Branch sign (``+1.0`` or ``-1.0``).
    correct
        If True, refine ``u`` at the predicted parameter ``p`` using Newton's method.

    Returns
    -------
    BranchSwitchGuess
        Predicted (or Newton-corrected) point ``(u, p)`` on the bifurcated branch.
    """
    if nf.kind in ("fold", "cusp", "degenerate"):
        raise ValueError(f"Cannot switch steady branches at bifurcation of kind '{nf.kind}'.")
    if abs(nf.b11) < 1e-14:
        raise ValueError("Transversality coefficient b11 is zero; cannot compute branch switch predictor.")

    alpha = float(sign) * abs(float(amplitude))
    v = np.asarray(nf.bp.v.real, dtype=np.float64).ravel()
    v = v / np.linalg.norm(v)

    if nf.kind == "transcritical":
        dp = -(nf.a1 / (2.0 * nf.b11)) * alpha
        u_pred = nf.bp.u + alpha * v + dp * nf.vp
    else:
        # Supercritical or subcritical pitchfork
        dp = -(nf.a2 / (6.0 * nf.b11)) * (alpha**2)
        u_pred = nf.bp.u + alpha * v + 0.5 * (alpha**2) * nf.h2 + dp * nf.vp

    p_pred = nf.bp.p + dp
    u_out = np.asarray(u_pred, dtype=np.float64).ravel()

    if correct:
        p_orig = problem.get_continuation_parameter()
        u_orig = problem.u.copy()
        try:
            problem.set_continuation_parameter(p_pred)
            problem.u = u_out
            problem.newton_solve()
            u_out = problem.u.copy()
        finally:
            problem.set_continuation_parameter(p_orig)
            problem.u = u_orig

    return BranchSwitchGuess(u=u_out, p=p_pred, direction=v * float(sign))


def _solve_projected_multi(J: Matrix, V: np.ndarray, W: np.ndarray, rhs: Array) -> Array:
    """Solve J x + V gamma = rhs, W^T x = 0 for an m-dimensional kernel."""
    N, m = V.shape
    rhs_arr = np.asarray(rhs, dtype=np.float64).ravel()
    full_rhs = np.concatenate([rhs_arr, np.zeros(m, dtype=np.float64)])
    if sp.issparse(J):
        J_csc = sp.csc_matrix(J, dtype=np.float64)
        top = sp.hstack((J_csc, sp.csc_matrix(V)), format="csc")
        bot = sp.hstack((sp.csc_matrix(W.T), sp.csc_matrix((m, m))), format="csc")
        mat = sp.vstack((top, bot), format="csc")
        sol = np.asarray(spla.spsolve(mat, full_rhs), dtype=np.float64)
    else:
        J_d = np.asarray(J, dtype=np.float64)
        mat_d = np.zeros((N + m, N + m), dtype=np.float64)
        mat_d[:N, :N] = J_d
        mat_d[:N, N:] = V
        mat_d[N:, :N] = W.T
        sol = np.asarray(np.linalg.solve(mat_d, full_rhs), dtype=np.float64)
    return cast(Array, sol[:N])


def _solve_abe_rays(
    B: np.ndarray,
    Q: np.ndarray,
    C: np.ndarray | None,
    degree: Literal[2, 3],
    n_random_starts: int = 24,
) -> list[tuple[Array, float]]:
    """
    Find all distinct nontrivial solution rays of the m-dimensional ABE.

    Solves ``B @ alpha * s + (1/2) Q[alpha, alpha] = 0`` (degree 2) or
    ``B @ alpha * s + (1/6) C[alpha, alpha, alpha] = 0`` (degree 3) for
    ``s in {+1, -1}`` using multi-start Newton from canonical axes, symmetric
    diagonals, and deterministic random directions.
    """
    m = B.shape[0]
    rng = np.random.default_rng(42)

    # Candidate initial seeds: coordinate axes, pairwise/full diagonals, and random directions
    seeds: list[np.ndarray] = []
    for i in range(m):
        e = np.zeros(m)
        e[i] = 1.0
        seeds.append(e)
        seeds.append(-e)
    for i in range(m):
        for j in range(i + 1, m):
            for si in (1.0, -1.0):
                for sj in (1.0, -1.0):
                    d = np.zeros(m)
                    d[i] = si
                    d[j] = sj
                    seeds.append(d / np.linalg.norm(d))
    if m >= 3:
        seeds.append(np.ones(m) / np.sqrt(m))
        seeds.append(-np.ones(m) / np.sqrt(m))
    for _ in range(n_random_starts):
        rand_vec = np.asarray(rng.standard_normal(m), dtype=np.float64)
        n = float(np.linalg.norm(rand_vec))
        if n > 0:
            seeds.append(rand_vec / n)

    found: list[tuple[Array, float]] = []

    for dp_sign in (1.0, -1.0):

        def abe_res(a: np.ndarray) -> np.ndarray:
            lin = dp_sign * (B @ a)
            if degree == 2:
                return np.asarray(lin + 0.5 * np.einsum("ijk,j,k->i", Q, a, a), dtype=np.float64)
            assert C is not None
            return np.asarray(lin + (1.0 / 6.0) * np.einsum("ijkl,j,k,l->i", C, a, a, a), dtype=np.float64)

        def abe_jac(a: np.ndarray) -> np.ndarray:
            if degree == 2:
                return np.asarray(
                    dp_sign * B + 0.5 * (np.einsum("ijk,k->ij", Q, a) + np.einsum("ikj,k->ij", Q, a)),
                    dtype=np.float64,
                )
            assert C is not None
            return np.asarray(
                dp_sign * B
                + (1.0 / 6.0)
                * (np.einsum("ijkl,k,l->ij", C, a, a) + np.einsum("ikjl,k,l->ij", C, a, a) + np.einsum("iklj,k,l->ij", C, a, a)),
                dtype=np.float64,
            )

        for seed in seeds:
            a = seed.copy()
            converged = False
            for _ in range(40):
                res_vec = abe_res(a)
                if float(np.max(np.abs(res_vec))) < 1e-11:
                    converged = True
                    break
                J_abe = abe_jac(a)
                try:
                    da = np.linalg.solve(J_abe, res_vec)
                except np.linalg.LinAlgError:
                    break
                a = a - da
                if float(np.linalg.norm(a)) > 1e6 or not np.all(np.isfinite(a)):
                    break
            if not converged:
                continue
            a_norm = float(np.linalg.norm(a))
            if a_norm < 1e-4:
                continue
            # Deduplicate identical solutions (up to floating-point tolerance)
            is_dup = False
            for prev_a, prev_s in found:
                if prev_s == dp_sign and float(np.linalg.norm(a - prev_a)) < 1e-4 * max(1.0, a_norm):
                    is_dup = True
                    break
            if not is_dup:
                found.append((np.asarray(a, dtype=np.float64), dp_sign))

    return found


def compute_non_simple_normal_form(
    problem: ProblemLike,
    u0: Array,
    p0: float,
    kernel_dim: int | None = None,
    V: np.ndarray | None = None,
    W: np.ndarray | None = None,
    zero_tol: float = 1e-5,
) -> NonSimpleNormalForm:
    """
    Compute reduced Algebraic Bifurcation Equations (ABE) for a high-multiplicity BP (m >= 2).

    Handles equivariant / non-simple branch points (e.g., 2D Swift-Hohenberg
    stripes/squares/hexagons) via Lyapunov-Schmidt reduction onto the
    m-dimensional kernel, solving the resulting quadratic or cubic polynomial
    system to discover all bifurcating solution branches.

    Parameters
    ----------
    problem
        Continuation problem.
    u0, p0
        State and parameter at the high-multiplicity branch point.
    kernel_dim
        Dimension ``m >= 2`` of the kernel (auto-detected via SVD if None and ``V`` is None).
    V, W
        Optional right and left kernel bases of shape ``(N, m)``.
    zero_tol
        Threshold for detecting zero singular values / vanishing quadratic tensor.

    Returns
    -------
    NonSimpleNormalForm
        Reduced ABE tensors and all discovered bifurcating branch rays.
    """
    u_vec = np.asarray(u0, dtype=np.float64).ravel()
    _, J, F_p, _ = _eval_state(problem, u_vec, p0)
    N = u_vec.size

    if V is None or W is None:
        J_d = _as_dense(J).astype(np.float64)
        U_svd, s_vals, Vt_svd = scipy.linalg.svd(J_d)
        if kernel_dim is None:
            m = int(np.sum(s_vals < zero_tol * max(1.0, float(s_vals[0]))))
        else:
            m = kernel_dim
        if m < 2:
            raise ValueError(f"Expected kernel dimension >= 2 for non-simple BP, detected m={m}.")
        V_mat = np.asarray(Vt_svd[-m:].T, dtype=np.float64)
        W_raw = np.asarray(U_svd[:, -m:], dtype=np.float64)
    else:
        V_mat = np.asarray(V, dtype=np.float64).reshape((N, -1))
        W_raw = np.asarray(W, dtype=np.float64).reshape((N, -1))
        m = V_mat.shape[1]

    # Biorthonormalize W^T V = I_m
    overlap = W_raw.T @ V_mat
    W_mat = np.asarray(W_raw @ np.linalg.inv(overlap).T, dtype=np.float64)

    # Parameter response vp solving J vp = -F_p orthogonal to W
    vp = _solve_projected_multi(J, V_mat, W_mat, -F_p)

    # Parameter-crossing matrix B[i, j] = w_i^T ( (dJ/dp) v_j + D^2F[v_j, vp] )
    h_p = FD_EPS_CENTRAL * max(1.0, abs(p0))
    J_pp = _eval_jacobian_at(problem, u_vec, p0 + h_p)
    J_pm = _eval_jacobian_at(problem, u_vec, p0 - h_p)
    B_mat = np.zeros((m, m), dtype=np.float64)
    vp_norm = float(np.linalg.norm(vp))
    for j in range(m):
        vj = V_mat[:, j]
        dJdp_vj = (np.asarray(J_pp.dot(vj), dtype=np.float64) - np.asarray(J_pm.dot(vj), dtype=np.float64)) / (2.0 * h_p)
        b_vjp = _d2f_real(problem, u_vec, p0, vj, vp) if vp_norm > 1e-14 else np.zeros_like(u_vec)
        B_mat[:, j] = W_mat.T @ (dJdp_vj + b_vjp)

    # Quadratic tensor Q[i, j, k] = w_i^T D^2F[v_j, v_k]
    Q_tens = np.zeros((m, m, m), dtype=np.float64)
    b2_cache: dict[tuple[int, int], Array] = {}
    for j in range(m):
        for k in range(j, m):
            b_jk = _d2f_real(problem, u_vec, p0, V_mat[:, j], V_mat[:, k])
            b2_cache[(j, k)] = b_jk
            b2_cache[(k, j)] = b_jk
            proj = W_mat.T @ b_jk
            Q_tens[:, j, k] = proj
            Q_tens[:, k, j] = proj

    if float(np.max(np.abs(Q_tens))) > zero_tol:
        degree: Literal[2, 3] = 2
        C_tens: np.ndarray | None = None
    else:
        degree = 3
        # Center-manifold quadratic corrections h_{jk} solving J h_{jk} = -D^2F[v_j, v_k]
        h2_cache: dict[tuple[int, int], Array] = {}
        for j in range(m):
            for k in range(j, m):
                b_jk = b2_cache[(j, k)]
                if float(np.linalg.norm(b_jk)) > 1e-14:
                    h_jk = _solve_projected_multi(J, V_mat, W_mat, -b_jk)
                else:
                    h_jk = np.zeros_like(u_vec)
                h2_cache[(j, k)] = h_jk
                h2_cache[(k, j)] = h_jk

        C_tens = np.zeros((m, m, m, m), dtype=np.float64)
        for j in range(m):
            for k in range(j, m):
                for ell in range(k, m):
                    c_jkl = np.asarray(_d3f_real(problem, u_vec, p0, V_mat[:, j], V_mat[:, k], V_mat[:, ell]), dtype=np.float64)
                    corr: np.ndarray = np.zeros(u_vec.size, dtype=np.float64)
                    for a_idx, b_idx, c_idx in ((j, k, ell), (k, j, ell), (ell, j, k)):
                        h_bc = h2_cache[(b_idx, c_idx)]
                        if float(np.linalg.norm(h_bc)) > 1e-14:
                            corr = corr + np.asarray(_d2f_real(problem, u_vec, p0, V_mat[:, a_idx], h_bc), dtype=np.float64)
                    proj_c = W_mat.T @ (c_jkl + corr)
                    for perm in (
                        (j, k, ell),
                        (j, ell, k),
                        (k, j, ell),
                        (k, ell, j),
                        (ell, j, k),
                        (ell, k, j),
                    ):
                        C_tens[:, perm[0], perm[1], perm[2]] = proj_c

    branches = _solve_abe_rays(B_mat, Q_tens, C_tens, degree)

    return NonSimpleNormalForm(
        degree=degree,
        u0=u_vec,
        p0=p0,
        V=V_mat,
        W=W_mat,
        B=B_mat,
        Q=Q_tens,
        C=C_tens,
        vp=vp,
        branches=branches,
    )


def switch_non_simple_branches(
    problem: ProblemLike,
    nf: NonSimpleNormalForm,
    delta_p_mag: float = 0.05,
    correct: bool = True,
) -> list[BranchSwitchGuess]:
    """
    Generate bifurcating branch starting points for all rays discovered in a :class:`NonSimpleNormalForm`.

    Parameters
    ----------
    problem
        Continuation problem.
    nf
        Computed :class:`NonSimpleNormalForm`.
    delta_p_mag
        Magnitude of the parameter step ``|delta_p| > 0`` away from the branch point.
    correct
        If True, refine each predicted state with Newton's method.

    Returns
    -------
    list[BranchSwitchGuess]
        List of distinct bifurcating branch points.
    """
    guesses: list[BranchSwitchGuess] = []
    scale = delta_p_mag if nf.degree == 2 else np.sqrt(delta_p_mag)
    p_orig = problem.get_continuation_parameter()
    u_orig = problem.u.copy()

    try:
        for alpha, dp_sign in nf.branches:
            dp = dp_sign * delta_p_mag
            direction = np.asarray(nf.V @ alpha, dtype=np.float64).ravel()
            u_pred = nf.u0 + scale * direction + dp * nf.vp
            p_pred = nf.p0 + dp
            u_out = u_pred.copy()
            if correct:
                try:
                    problem.set_continuation_parameter(p_pred)
                    problem.u = u_pred
                    problem.newton_solve()
                    u_out = problem.u.copy()
                except np.linalg.LinAlgError:
                    continue
            dir_norm = float(np.linalg.norm(direction))
            guesses.append(
                BranchSwitchGuess(
                    u=u_out,
                    p=p_pred,
                    direction=direction / dir_norm if dir_norm > 0 else direction,
                )
            )
    finally:
        problem.set_continuation_parameter(p_orig)
        problem.u = u_orig

    return guesses


def compute_hopf_normal_form(
    problem: ProblemLike,
    hp: BifurcationPoint,
    bautin_tol: float = 1e-6,
) -> HopfNormalForm:
    """
    Compute the Kuznetsov Hopf normal form and First Lyapunov Coefficient ``l_1``.

    Uses Kuznetsov Theorem 3.5 / §5.4:
      - ``h_11 = -J^{-1} D^2F[v, conj(v)]``
      - ``h_20 = (2 i omega M - J)^{-1} D^2F[v, v]``
      - ``c_1(0) = 0.5 * <w, D^3F[v, v, conj(v)] + 2 D^2F[v, h_11] + D^2F[conj(v), h_20]>``
      - ``l_1 = Re(c_1(0)) / omega``

    With ``l_1 < 0`` indicating a supercritical Hopf (stable limit cycle) and
    ``l_1 > 0`` indicating a subcritical Hopf (unstable limit cycle).

    Parameters
    ----------
    problem
        Continuation problem.
    hp
        Localized Hopf :class:`BifurcationPoint` (``kind == "HP"``).
    bautin_tol
        Threshold below which ``|l_1|`` is classified as a Bautin (degenerate Hopf) point.

    Returns
    -------
    HopfNormalForm
        Complex coefficient ``c1``, first Lyapunov coefficient ``l1``, crossing
        derivative ``lambda_prime``, and harmonic correction vectors.
    """
    u0 = np.asarray(hp.u, dtype=np.float64).ravel()
    p0 = float(hp.p)
    omega = float(hp.omega)
    _, J, F_p, M = _eval_state(problem, u0, p0)

    # Normalize v (||v|| = 1) and w (<w, M v> = w^H M v = 1)
    v = np.asarray(hp.v, dtype=np.complex128).ravel()
    v = v / np.linalg.norm(v)
    w = np.asarray(hp.w, dtype=np.complex128).ravel()
    wMv = complex(np.vdot(w, M.dot(v)))
    if abs(wMv) < 1e-14:
        raise ValueError("Degenerate Hopf eigenvectors: w^H M v == 0 (possible Bogdanov-Takens point).")
    w = w / wMv.conjugate()

    # Real quadratic term B(v, conj(v)) = B(v_R, v_R) + B(v_I, v_I)
    vr, vi = np.asarray(v.real, dtype=np.float64), np.asarray(v.imag, dtype=np.float64)
    b_vvbar = _d2f_real(problem, u0, p0, vr, vr) + _d2f_real(problem, u0, p0, vi, vi)
    b_vv = _d2f_complex(problem, u0, p0, v, v)

    # Solve J h11 = -B(v, conj(v))  and  (2 i omega M - J) h20 = B(v, v)
    if sp.issparse(J) or sp.issparse(M):
        J_csc = sp.csc_matrix(J, dtype=np.float64)
        h11 = np.asarray(spla.spsolve(J_csc, -b_vvbar), dtype=np.float64)
        A2 = 2j * omega * sp.csc_matrix(M, dtype=np.complex128) - sp.csc_matrix(J, dtype=np.complex128)
        h20 = np.asarray(spla.spsolve(A2, b_vv), dtype=np.complex128)
        vp = np.asarray(spla.spsolve(J_csc, -F_p), dtype=np.float64)
    else:
        J_d = np.asarray(J, dtype=np.float64)
        M_d = np.asarray(M, dtype=np.float64)
        h11 = np.asarray(scipy.linalg.solve(J_d, -b_vvbar), dtype=np.float64)
        h20 = np.asarray(scipy.linalg.solve(2j * omega * M_d - J_d, b_vv), dtype=np.complex128)
        vp = np.asarray(scipy.linalg.solve(J_d, -F_p), dtype=np.float64)

    # Kuznetsov cubic coefficient c1(0)
    c_vv_vbar = _d3f_vv_vbar(problem, u0, p0, v)
    b_v_h11 = _d2f_complex(problem, u0, p0, v, h11.astype(np.complex128))
    b_vbar_h20 = _d2f_complex(problem, u0, p0, v.conj(), h20)
    c1 = 0.5 * complex(np.vdot(w, c_vv_vbar + 2.0 * b_v_h11 + b_vbar_h20))
    l1 = float(c1.real / omega)

    # Eigenvalue crossing speed lambda'(p0) = w^H ( (dJ/dp) v + D^2F[v, vp] )
    h_p = FD_EPS_CENTRAL * max(1.0, abs(p0))
    J_pp = _eval_jacobian_at(problem, u0, p0 + h_p)
    J_pm = _eval_jacobian_at(problem, u0, p0 - h_p)
    dJdp_v = (np.asarray(J_pp.dot(vr)) - np.asarray(J_pm.dot(vr))) / (2.0 * h_p) + 1j * (
        np.asarray(J_pp.dot(vi)) - np.asarray(J_pm.dot(vi))
    ) / (2.0 * h_p)
    b_v_vp = _d2f_complex(problem, u0, p0, v, vp.astype(np.complex128)) if float(np.linalg.norm(vp)) > 1e-14 else np.zeros_like(v)
    lambda_prime = complex(np.vdot(w, dJdp_v + b_v_vp))

    kind: Literal["supercritical", "subcritical", "bautin"]
    if abs(l1) <= bautin_tol:
        kind = "bautin"
    elif l1 < 0.0:
        kind = "supercritical"
    else:
        kind = "subcritical"

    return HopfNormalForm(
        kind=kind,
        c1=c1,
        l1=l1,
        lambda_prime=lambda_prime,
        h11=h11,
        h20=h20,
        hp=hp,
    )


def switch_hopf_branch(
    problem: ProblemLike,
    hp: BifurcationPoint,
    amplitude: float = 0.1,
    Nt: int = 60,
    normal_form: HopfNormalForm | None = None,
    reference_equation: Equation | None = None,
) -> HopfBranchGuess:
    """
    Initialize a periodic orbit directly from a Hopf point without time-stepping.

    Uses the Hopf normal form expansion::

        u(tau) = u_0 + 2 * eps * Re(exp(2 * pi * i * tau) * v) + eps^2 * (h_11 + Re(exp(4 * pi * i * tau) * h_20))
        T      = 2 * pi / omega
        p      = p_0 - (Re(c_1(0)) / Re(lambda'(p_0))) * eps^2

    where ``eps`` is scaled so the leading harmonic has peak amplitude ``amplitude``.

    Parameters
    ----------
    problem
        Continuation problem.
    hp
        Localized Hopf :class:`BifurcationPoint`.
    amplitude
        Desired oscillation amplitude ``> 0``.
    Nt
        Number of normalized periodic time points.
    normal_form
        Optional precomputed :class:`HopfNormalForm` (computed automatically if None).
    reference_equation
        Optional :class:`bice.core.equation.Equation` to wrap in a ready-to-continue
        :class:`TimePeriodicOrbitHandler`.

    Returns
    -------
    HopfBranchGuess
        Initial periodic orbit, period ``T``, parameter ``p``, and optional handler.
    """
    nf = normal_form if normal_form is not None else compute_hopf_normal_form(problem, hp)
    u0 = np.asarray(hp.u, dtype=np.float64).ravel()
    v = np.asarray(hp.v, dtype=np.complex128).ravel()
    v = v / np.linalg.norm(v)
    T = 2.0 * np.pi / float(hp.omega)
    t_norm = np.linspace(0.0, 1.0, Nt, endpoint=False)

    # First harmonic profile Re(exp(2*pi*i*t) * v)
    phases = np.exp(2j * np.pi * t_norm)
    harm1 = 2.0 * np.real(np.outer(phases, v))
    peak = float(np.max(np.linalg.norm(harm1, axis=1)))
    eps = abs(float(amplitude)) / max(peak, 1e-12)

    # Second-order harmonic correction eps^2 * (h11 + Re(exp(4*pi*i*t) * h20))
    harm2 = nf.h11[None, :] + np.real(np.outer(phases**2, nf.h20))
    orbit = u0[None, :] + eps * harm1 + (eps**2) * harm2

    if abs(nf.lambda_prime.real) > 1e-14:
        dp = -(nf.c1.real / nf.lambda_prime.real) * (eps**2)
    else:
        dp = eps**2
    p_pred = float(hp.p) + dp

    handler: TimePeriodicOrbitHandler | None = None
    if reference_equation is not None:
        handler = TimePeriodicOrbitHandler(reference_equation, T=T, Nt=Nt)
        handler.u = np.append(orbit.ravel(), T)

    return HopfBranchGuess(
        orbit=np.asarray(orbit, dtype=np.float64),
        T=T,
        p=p_pred,
        t=t_norm,
        handler=handler,
    )
