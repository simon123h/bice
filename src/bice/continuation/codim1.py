"""Codimension-1 bifurcation detection, classification, and minimally augmented localization."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, cast

import numpy as np
import scipy.linalg
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from bice.core.derivatives import FD_EPS_CENTRAL
from bice.core.solvers import BorderedLinearSolver, KellerBorderedLinearSolver
from bice.core.types import Array, Matrix

if TYPE_CHECKING:
    from bice.core.continuation_problem import ContinuationProblemProtocol
    from bice.core.problem import Problem

    type ProblemLike = Problem | ContinuationProblemProtocol


@dataclass
class BifurcationPoint:
    """
    Localized codimension-1 bifurcation point with right and left nullvectors.

    Attributes
    ----------
    kind
        Bifurcation type: ``"LP"`` (Fold / Limit Point), ``"BP"`` (Branch Point),
        or ``"HP"`` (Hopf).
    u
        State vector at the bifurcation point.
    p
        Continuation parameter value at the bifurcation point.
    omega
        Hopf angular frequency ``omega > 0`` (0.0 for steady bifurcations).
    v
        Right nullvector (or complex Hopf eigenvector) of unit norm.
    w
        Left/adjoint nullvector normalized so ``w^H v = 1`` (or ``w^H M v = 1`` for Hopf).
    converged
        Whether Newton localization converged within tolerance.
    niterations
        Number of Newton iterations performed.
    residual_norm
        Final max-abs residual norm of the minimally augmented system.
    """

    kind: Literal["LP", "BP", "HP"]
    u: Array
    p: float
    omega: float
    v: Array
    w: Array
    converged: bool
    niterations: int
    residual_norm: float


def _as_dense(A: Matrix) -> np.ndarray:
    """Convert sparse or dense matrix to a NumPy ndarray."""
    return A.toarray() if isinstance(A, sp.spmatrix) else np.asarray(A)


def _normalize_real(vec: Array) -> Array:
    """Return a real float64 unit vector."""
    arr = np.asarray(vec, dtype=np.float64).ravel()
    n = float(np.linalg.norm(arr))
    return arr / n if n > 0.0 else arr


def _normalize_complex(vec: Array) -> Array:
    """Return a complex128 unit vector."""
    arr = np.asarray(vec, dtype=np.complex128).ravel()
    n = float(np.linalg.norm(arr))
    return arr / n if n > 0.0 else arr


def _eval_state(problem: ProblemLike, u: Array, p: float) -> tuple[Array, Matrix, Array, Matrix]:
    """Evaluate (F, J, dF/dp, M) at (u, p) without permanently mutating problem."""
    p_orig = problem.get_continuation_parameter()
    try:
        problem.set_continuation_parameter(p)
        F = np.asarray(problem.rhs(u), dtype=np.float64).ravel()
        J = problem.jacobian(u)
        M = problem.mass_matrix()

        drhs_dp_fn = getattr(problem, "drhs_dp", None)
        F_p: Array | None = None
        if callable(drhs_dp_fn):
            raw = drhs_dp_fn(u)
            if raw is not None:
                F_p = np.asarray(raw, dtype=np.float64).ravel()

        if F_p is None:
            eps = FD_EPS_CENTRAL * max(1.0, abs(p))
            problem.set_continuation_parameter(p + eps)
            F_plus = np.asarray(problem.rhs(u), dtype=np.float64).ravel()
            problem.set_continuation_parameter(p - eps)
            F_minus = np.asarray(problem.rhs(u), dtype=np.float64).ravel()
            F_p = (F_plus - F_minus) / (2.0 * eps)

        return F, J, F_p, M
    finally:
        problem.set_continuation_parameter(p_orig)


def _eval_jacobian_at(problem: ProblemLike, u: Array, p: float) -> Matrix:
    """Evaluate J(u, p) without permanently mutating problem parameter."""
    p_orig = problem.get_continuation_parameter()
    try:
        problem.set_continuation_parameter(p)
        return problem.jacobian(u)
    finally:
        problem.set_continuation_parameter(p_orig)


def _eval_rhs_at(problem: ProblemLike, u: Array, p: float) -> Array:
    """Evaluate F(u, p) without permanently mutating problem parameter."""
    p_orig = problem.get_continuation_parameter()
    try:
        problem.set_continuation_parameter(p)
        return np.asarray(problem.rhs(u), dtype=np.float64).ravel()
    finally:
        problem.set_continuation_parameter(p_orig)


def solve_complex_bordered(
    A: Matrix,
    b: Array,
    c: Array,
    d: complex,
    f: Array,
    g: complex,
) -> tuple[Array, complex]:
    """
    Solve a complex ``(N + 1) x (N + 1)`` bordered system.

    Solves::

        [ A    b ] [ x ]   [ f ]
        [ c^H  d ] [ y ] = [ g ]

    Uses Keller block elimination with automatic direct fallback when ``A`` is
    singular (e.g., right at a Hopf point where ``A = J - i * omega * M`` is
    singular).
    """
    N = f.size
    b_c = np.asarray(b, dtype=np.complex128).ravel()
    c_c = np.asarray(c, dtype=np.complex128).ravel()
    f_c = np.asarray(f, dtype=np.complex128).ravel()

    def _direct() -> tuple[Array, complex]:
        rhs = np.append(f_c, complex(g))
        if sp.issparse(A):
            A_csc = sp.csc_matrix(A, dtype=np.complex128)
            top = sp.hstack((A_csc, b_c.reshape((N, 1))), format="csc")
            bot = sp.csc_matrix(np.append(c_c.conj(), complex(d)).reshape((1, N + 1)))
            mat = sp.vstack((top, bot), format="csc")
            sol = np.asarray(spla.spsolve(mat, rhs), dtype=np.complex128)
        else:
            A_d = np.asarray(A, dtype=np.complex128)
            mat_d = np.empty((N + 1, N + 1), dtype=np.complex128)
            mat_d[:N, :N] = A_d
            mat_d[:N, N] = b_c
            mat_d[N, :N] = c_c.conj()
            mat_d[N, N] = complex(d)
            sol = np.asarray(np.linalg.solve(mat_d, rhs), dtype=np.complex128)
        return cast(Array, sol[:N]), complex(sol[N])

    try:
        if sp.issparse(A):
            lu = spla.splu(sp.csc_matrix(A, dtype=np.complex128))
            v = np.asarray(lu.solve(b_c), dtype=np.complex128)
            w = np.asarray(lu.solve(f_c), dtype=np.complex128)
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", scipy.linalg.LinAlgWarning)
                lu_piv = scipy.linalg.lu_factor(np.asarray(A, dtype=np.complex128))
            if np.any(np.abs(np.diag(lu_piv[0])) < 1e-14):
                return _direct()
            v = np.asarray(scipy.linalg.lu_solve(lu_piv, b_c), dtype=np.complex128)
            w = np.asarray(scipy.linalg.lu_solve(lu_piv, f_c), dtype=np.complex128)

        schur = complex(d) - complex(np.vdot(c_c, v))
        if not np.isfinite(schur) or abs(schur) < 1e-14:
            return _direct()
        y = (complex(g) - complex(np.vdot(c_c, w))) / schur
        x = cast(Array, w - y * v)
        if not (np.all(np.isfinite(x)) and np.isfinite(y)):
            return _direct()

        res_top = f_c - (A.dot(x) + b_c * y)
        res_bot = complex(g) - (complex(np.vdot(c_c, x)) + complex(d) * y)
        res_norm = max(float(np.max(np.abs(res_top))) if res_top.size > 0 else 0.0, abs(res_bot))
        scale = max(float(np.max(np.abs(f_c))) if f_c.size > 0 else 0.0, abs(g), 1.0)
        if res_norm > 1e-8 * scale:
            return _direct()
        return x, y
    except (RuntimeError, np.linalg.LinAlgError):
        return _direct()


def solve_2bordered(
    J: Matrix,
    B: np.ndarray,
    C: np.ndarray,
    D: np.ndarray,
    f: Array,
    g: np.ndarray,
) -> tuple[Array, np.ndarray]:
    """
    Solve a real ``(N + 2) x (N + 2)`` block-bordered linear system.

    Solves::

        [ J  B ] [ x ]   [ f ]
        [ C  D ] [ y ] = [ g ]

    where ``B`` has shape ``(N, 2)``, ``C`` has shape ``(2, N)``, ``D`` has
    shape ``(2, 2)``, and ``g`` has shape ``(2,)``. Uses block elimination
    with one LU factorization of ``J`` and automatic direct fallback if ``J``
    is singular or ill-conditioned.
    """
    N = f.size
    B_arr = np.asarray(B, dtype=np.float64).reshape((N, 2))
    C_arr = np.asarray(C, dtype=np.float64).reshape((2, N))
    D_arr = np.asarray(D, dtype=np.float64).reshape((2, 2))
    f_arr = np.asarray(f, dtype=np.float64).ravel()
    g_arr = np.asarray(g, dtype=np.float64).ravel()

    def _direct() -> tuple[Array, np.ndarray]:
        rhs = np.concatenate((f_arr, g_arr))
        if sp.issparse(J):
            J_csc = sp.csc_matrix(J, dtype=np.float64)
            top = sp.hstack((J_csc, sp.csc_matrix(B_arr)), format="csc")
            bot = sp.hstack((sp.csc_matrix(C_arr), sp.csc_matrix(D_arr)), format="csc")
            mat = sp.vstack((top, bot), format="csc")
            sol = np.asarray(spla.spsolve(mat, rhs), dtype=np.float64)
        else:
            J_d = np.asarray(J, dtype=np.float64)
            mat_d = np.empty((N + 2, N + 2), dtype=np.float64)
            mat_d[:N, :N] = J_d
            mat_d[:N, N:] = B_arr
            mat_d[N:, :N] = C_arr
            mat_d[N:, N:] = D_arr
            sol = np.asarray(np.linalg.solve(mat_d, rhs), dtype=np.float64)
        return cast(Array, sol[:N]), np.asarray(sol[N:], dtype=np.float64)

    try:
        if sp.issparse(J):
            lu = spla.splu(sp.csc_matrix(J, dtype=np.float64))
            V = np.column_stack([lu.solve(B_arr[:, 0]), lu.solve(B_arr[:, 1])])
            w = np.asarray(lu.solve(f_arr), dtype=np.float64)
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", scipy.linalg.LinAlgWarning)
                lu_piv = scipy.linalg.lu_factor(np.asarray(J, dtype=np.float64))
            if np.any(np.abs(np.diag(lu_piv[0])) < 1e-14):
                return _direct()
            V = np.column_stack([scipy.linalg.lu_solve(lu_piv, B_arr[:, 0]), scipy.linalg.lu_solve(lu_piv, B_arr[:, 1])])
            w = np.asarray(scipy.linalg.lu_solve(lu_piv, f_arr), dtype=np.float64)

        if not (np.all(np.isfinite(V)) and np.all(np.isfinite(w))):
            return _direct()

        S = D_arr - C_arr @ V
        if not np.all(np.isfinite(S)) or abs(float(np.linalg.det(S))) < 1e-14:
            return _direct()
        y = np.asarray(np.linalg.solve(S, g_arr - C_arr @ w), dtype=np.float64)
        x = cast(Array, w - V @ y)
        if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
            return _direct()

        res_top = f_arr - (J.dot(x) + B_arr @ y)
        res_bot = g_arr - (C_arr @ x + D_arr @ y)
        res_norm = max(float(np.max(np.abs(res_top))) if res_top.size > 0 else 0.0, float(np.max(np.abs(res_bot))))
        scale = max(float(np.max(np.abs(f_arr))) if f_arr.size > 0 else 0.0, float(np.max(np.abs(g_arr))), 1.0)
        if res_norm > 1e-8 * scale:
            return _direct()
        return x, y
    except (RuntimeError, np.linalg.LinAlgError):
        return _direct()


def compute_null_vectors(
    J: Matrix,
    M: Matrix | None = None,
    omega: float = 0.0,
) -> tuple[Array, Array]:
    """
    Compute approximate right and left eigenvectors ``(v, w)`` closest to ``i * omega``.

    For ``omega == 0`` (steady bifurcations), computes real unit vectors ``v``
    and ``w`` corresponding to the smallest singular value / smallest-magnitude
    eigenvalue of ``J`` (with ``w^T v > 0``).

    For ``omega != 0`` (Hopf bifurcations), computes complex eigenvectors
    satisfying ``J v ≈ i * omega * M v`` and ``J^T w ≈ -i * omega * M^T w``.
    """
    N = J.shape[0]
    if omega == 0.0:
        if N <= 64 or not sp.issparse(J):
            J_d = _as_dense(J).astype(np.float64)
            U, _, Vt = scipy.linalg.svd(J_d)
            v = np.asarray(Vt[-1], dtype=np.float64)
            w = np.asarray(U[:, -1], dtype=np.float64)
        else:
            _, vr = spla.eigs(sp.csc_matrix(J), k=1, M=M, sigma=0.0, which="LM")
            _, vl = spla.eigs(sp.csc_matrix(J).T, k=1, M=M.T if M is not None else None, sigma=0.0, which="LM")
            v = np.asarray(vr[:, 0].real, dtype=np.float64)
            w = np.asarray(vl[:, 0].real, dtype=np.float64)
        v = v / np.linalg.norm(v)
        w = w / np.linalg.norm(w)
        if float(np.dot(w, v)) < 0.0:
            w = -w
        return v, w

    # Complex Hopf case: shift near +i * omega for right, -i * omega for left (A^H w = 0)
    shift = 1j * omega
    if N <= 64 or not sp.issparse(J):
        J_d = _as_dense(J).astype(np.complex128)
        M_d = np.eye(N, dtype=np.complex128) if M is None else _as_dense(M).astype(np.complex128)
        A = J_d - shift * M_d
        U, _, Vh = scipy.linalg.svd(A)
        v = np.asarray(Vh[-1].conj(), dtype=np.complex128)
        w = np.asarray(U[:, -1], dtype=np.complex128)
    else:
        J_c = sp.csc_matrix(J, dtype=np.complex128)
        M_c = sp.eye(N, format="csc", dtype=np.complex128) if M is None else sp.csc_matrix(M, dtype=np.complex128)
        _, vr = spla.eigs(J_c, k=1, M=M_c, sigma=shift, which="LM")
        _, vl = spla.eigs(J_c.T.conj(), k=1, M=M_c.T.conj(), sigma=-shift, which="LM")
        v = np.asarray(vr[:, 0], dtype=np.complex128)
        w = np.asarray(vl[:, 0], dtype=np.complex128)

    v = v / np.linalg.norm(v)
    w = w / np.linalg.norm(w)
    return v, w


def fold_test_function(
    J: Matrix,
    b: Array,
    c: Array,
    bordered_solver: BorderedLinearSolver | None = None,
) -> tuple[float, Array, Array]:
    """
    Evaluate the minimally augmented Fold/BP scalar test function ``g(u, p)``.

    Solves::

        [ J   b ] [ v ] = [ 0 ]      and      [ J^T  c ] [ w ] = [ 0 ]
        [ c^T 0 ] [ g ]   [ 1 ]               [ b^T  0 ] [ g ]   [ 1 ]

    so ``g == 0`` if and only if ``J`` is singular, with ``v`` and ``w``
    approaching the right and left nullvectors normalized by ``c^T v = 1``
    and ``b^T w = 1``.

    Returns
    -------
    tuple[float, Array, Array]
        ``(g, v, w)``.
    """
    solver = bordered_solver if bordered_solver is not None else KellerBorderedLinearSolver()
    N = J.shape[0]
    zeros = np.zeros(N, dtype=np.float64)
    v, g = solver.solve(J, b, c, 0.0, zeros, 1.0)
    J_T = J.T.tocsr() if isinstance(J, sp.spmatrix) else np.asarray(J).T
    w, _ = solver.solve(J_T, c, b, 0.0, zeros, 1.0)
    return float(g), v, w


def hopf_test_function(
    J: Matrix,
    M: Matrix,
    omega: float,
    b: Array,
    c: Array,
) -> tuple[complex, Array, Array]:
    """
    Evaluate the minimally augmented complex Hopf test function ``g(u, p, omega)``.

    Solves with ``A = J - i * omega * M``::

        [ A    b ] [ v ] = [ 0 ]      and      [ A^H  c ] [ w ] = [ 0 ]
        [ c^H  0 ] [ g ]   [ 1 ]               [ b^H  0 ] [ g* ]  [ 1 ]

    so ``g == 0`` if and only if ``i * omega`` is an eigenvalue of ``(J, M)``.

    Returns
    -------
    tuple[complex, Array, Array]
        ``(g, v, w)`` where ``v`` satisfies ``c^H v = 1`` and ``w`` satisfies ``b^H w = 1``.
    """
    N = J.shape[0]
    zeros = np.zeros(N, dtype=np.complex128)
    if sp.issparse(J) or sp.issparse(M):
        A_sp = sp.csc_matrix(J, dtype=np.complex128) - 1j * omega * sp.csc_matrix(M, dtype=np.complex128)
        A: Matrix = A_sp
        A_H: Matrix = sp.csc_matrix(A_sp.T.conj())
    else:
        A = np.asarray(J, dtype=np.complex128) - 1j * omega * np.asarray(M, dtype=np.complex128)
        A_H = A.T.conj()

    v, g = solve_complex_bordered(A, b, c, 0.0, zeros, 1.0)
    w, _ = solve_complex_bordered(A_H, c, b, 0.0, zeros, 1.0)
    return g, v, w


def _g_gradients_real(
    problem: ProblemLike,
    u: Array,
    p: float,
    v: Array,
    w: Array,
    eps_u: float = 1e-6,
    eps_p: float = FD_EPS_CENTRAL,
) -> tuple[Array, float]:
    """
    Compute exact Govaerts gradients ``(g_u, g_p)`` of ``g(u, p)`` in O(1) Jacobian calls.

    Uses the Hessian symmetry identity:
      g_u = -d/deps [ J(u + eps*v, p)^T w ]_{eps=0}
      g_p = -w^T (dJ/dp) v
    """
    v_norm = float(np.linalg.norm(v))
    h_u = eps_u * max(1.0, float(np.linalg.norm(u))) / max(v_norm, 1e-12)
    J_up = _eval_jacobian_at(problem, u + h_u * v, p)
    J_um = _eval_jacobian_at(problem, u - h_u * v, p)
    g_u = -(np.asarray(J_up.T.dot(w)) - np.asarray(J_um.T.dot(w))) / (2.0 * h_u)

    h_p = eps_p * max(1.0, abs(p))
    J_pp = _eval_jacobian_at(problem, u, p + h_p)
    J_pm = _eval_jacobian_at(problem, u, p - h_p)
    g_p = -float(np.dot(w, np.asarray(J_pp.dot(v)) - np.asarray(J_pm.dot(v)))) / (2.0 * h_p)
    return cast(Array, np.asarray(g_u, dtype=np.float64).ravel()), g_p


def locate_fold(
    problem: ProblemLike,
    u0: Array | None = None,
    p0: float | None = None,
    v0: Array | None = None,
    w0: Array | None = None,
    tol: float = 1e-10,
    max_iter: int = 30,
    bordered_solver: BorderedLinearSolver | None = None,
) -> BifurcationPoint:
    """
    Locate a Fold (Limit Point, LP) using the Govaerts minimally augmented system.

    Solves the ``(N + 1)``-dimensional system ``F(u, p) = 0, g(u, p) = 0`` via
    Newton's method with O(1)-cost adjoint gradients and bordered linear solves,
    achieving quadratic convergence in O(N) memory.

    Parameters
    ----------
    problem
        Continuation problem (``Problem`` or ``ContinuationProblem``).
    u0, p0
        Initial state and parameter guess (defaults to ``problem.u`` and current parameter).
    v0, w0
        Optional initial right/left nullvector guesses.
    tol
        Convergence tolerance on both residual and Newton step norms.
    max_iter
        Maximum Newton iterations.
    bordered_solver
        Optional bordered linear solver (defaults to :class:`KellerBorderedLinearSolver`).

    Returns
    -------
    BifurcationPoint
        Localized Fold point with ``kind="LP"`` and normalized nullvectors ``(v, w)``.
    """
    solver = bordered_solver if bordered_solver is not None else KellerBorderedLinearSolver()
    u = np.asarray(problem.u if u0 is None else u0, dtype=np.float64).ravel().copy()
    p = float(problem.get_continuation_parameter() if p0 is None else p0)

    _, J0, _, M0 = _eval_state(problem, u, p)
    if v0 is None or w0 is None:
        v_init, w_init = compute_null_vectors(J0, M0, omega=0.0)
        c = v_init.copy() if v0 is None else np.asarray(v0, dtype=np.float64).ravel()
        b = w_init.copy() if w0 is None else np.asarray(w0, dtype=np.float64).ravel()
    else:
        c = np.asarray(v0, dtype=np.float64).ravel()
        b = np.asarray(w0, dtype=np.float64).ravel()
    c = _normalize_real(c)
    b = _normalize_real(b)

    converged = False
    res_norm = np.inf
    v = c.copy()
    w = b.copy()
    it = 0

    for it in range(1, max_iter + 1):
        F, J, F_p, _ = _eval_state(problem, u, p)
        g, v, w = fold_test_function(J, b, c, bordered_solver=solver)
        res_norm = max(float(np.max(np.abs(F))) if F.size > 0 else 0.0, abs(g))
        if res_norm < tol:
            converged = True
            break

        g_u, g_p = _g_gradients_real(problem, u, p, v, w)
        du, dp = solver.solve(J, F_p, g_u, g_p, F, g)
        u = np.asarray(u - du, dtype=np.float64)
        p = p - dp

        step_norm = float(np.sqrt(np.dot(du, du) + dp * dp))
        if step_norm < tol:
            F_chk, J_chk, _, _ = _eval_state(problem, u, p)
            g_chk, v, w = fold_test_function(J_chk, b, c, bordered_solver=solver)
            res_norm = max(float(np.max(np.abs(F_chk))) if F_chk.size > 0 else 0.0, abs(g_chk))
            if res_norm < tol * 10.0:
                converged = True
                break

        # Refresh borders gently to stay well-conditioned far from initial guess
        if float(np.linalg.norm(v)) > 0.0 and float(np.linalg.norm(w)) > 0.0:
            c = _normalize_real(v)
            b = _normalize_real(w)

    # Normalize final nullvectors: ||v|| = 1, w^T v = 1
    v_out = _normalize_real(v)
    wv = float(np.dot(w, v_out))
    w_out = np.asarray(w / wv, dtype=np.float64) if abs(wv) > 1e-14 else _normalize_real(w)

    return BifurcationPoint(
        kind="LP",
        u=u,
        p=p,
        omega=0.0,
        v=v_out,
        w=w_out,
        converged=converged,
        niterations=it,
        residual_norm=res_norm,
    )


def locate_branch_point(
    problem: ProblemLike,
    u0: Array | None = None,
    p0: float | None = None,
    v0: Array | None = None,
    w0: Array | None = None,
    tol: float = 1e-10,
    max_iter: int = 30,
    bordered_solver: BorderedLinearSolver | None = None,
) -> BifurcationPoint:
    """
    Locate a Simple Branch Point (BP) via the Griewank-Reddien minimally augmented system.

    Solves the nonsingular ``(N + 2)``-dimensional unfolded system::

        F(u, p) + mu * b = 0
        g(u, p)          = 0
        w(u, p)^T F_p    = 0

    for ``(u, p, mu)``, where ``mu = 0`` at any true branch point. Uses exact
    adjoint derivatives in O(1) Jacobian evaluations per Newton step.

    Parameters
    ----------
    problem
        Continuation problem.
    u0, p0
        Initial state and parameter guess.
    v0, w0
        Optional initial right/left nullvector guesses.
    tol
        Convergence tolerance.
    max_iter
        Maximum Newton iterations.
    bordered_solver
        Optional bordered linear solver.

    Returns
    -------
    BifurcationPoint
        Localized Branch Point with ``kind="BP"`` and normalized nullvectors ``(v, w)``.
    """
    solver = bordered_solver if bordered_solver is not None else KellerBorderedLinearSolver()
    u = np.asarray(problem.u if u0 is None else u0, dtype=np.float64).ravel().copy()
    p = float(problem.get_continuation_parameter() if p0 is None else p0)
    mu = 0.0

    _, J0, _, M0 = _eval_state(problem, u, p)
    if v0 is None or w0 is None:
        v_init, w_init = compute_null_vectors(J0, M0, omega=0.0)
        c = v_init.copy() if v0 is None else np.asarray(v0, dtype=np.float64).ravel()
        b = w_init.copy() if w0 is None else np.asarray(w0, dtype=np.float64).ravel()
    else:
        c = np.asarray(v0, dtype=np.float64).ravel()
        b = np.asarray(w0, dtype=np.float64).ravel()
    c = _normalize_real(c)
    b = _normalize_real(b)

    converged = False
    res_norm = np.inf
    v = c.copy()
    w = b.copy()
    it = 0

    for it in range(1, max_iter + 1):
        F, J, F_p, _ = _eval_state(problem, u, p)
        g, v, w = fold_test_function(J, b, c, bordered_solver=solver)
        h = float(np.dot(w, F_p))
        F_aug = F + mu * b
        res_norm = max(float(np.max(np.abs(F_aug))) if F_aug.size > 0 else 0.0, abs(g), abs(h))
        if res_norm < tol:
            converged = True
            break

        # Exact O(1) gradients of g(u, p)
        g_u, g_p = _g_gradients_real(problem, u, p, v, w)

        # Exact O(1) gradients of h(u, p) = w(u, p)^T F_p(u, p) via adjoint z:
        # [ J   b ] [ z     ] = [ -F_p ]
        # [ c^T 0 ] [ gamma ]   [  0   ]
        z, _ = solver.solve(J, b, c, 0.0, -F_p, 0.0)
        eps_p = FD_EPS_CENTRAL * max(1.0, abs(p))
        J_pp = _eval_jacobian_at(problem, u, p + eps_p)
        J_pm = _eval_jacobian_at(problem, u, p - eps_p)
        # (dF_p/du)^T w = (dJ/dp)^T w
        h_u_term1 = (np.asarray(J_pp.T.dot(w)) - np.asarray(J_pm.T.dot(w))) / (2.0 * eps_p)

        z_norm = float(np.linalg.norm(z))
        if z_norm > 1e-14:
            eps_z = 1e-6 * max(1.0, float(np.linalg.norm(u))) / z_norm
            J_zp = _eval_jacobian_at(problem, u + eps_z * z, p)
            J_zm = _eval_jacobian_at(problem, u - eps_z * z, p)
            h_u_term2 = (np.asarray(J_zp.T.dot(w)) - np.asarray(J_zm.T.dot(w))) / (2.0 * eps_z)
            h_p_term2 = float(np.dot(w, np.asarray(J_pp.dot(z)) - np.asarray(J_pm.dot(z)))) / (2.0 * eps_p)
        else:
            h_u_term2 = np.zeros_like(u)
            h_p_term2 = 0.0

        h_u = np.asarray(h_u_term1 + h_u_term2, dtype=np.float64).ravel()
        # F_pp via central second difference
        F_plus = _eval_rhs_at(problem, u, p + eps_p)
        F_minus = _eval_rhs_at(problem, u, p - eps_p)
        F_pp = (F_plus - 2.0 * F + F_minus) / (eps_p * eps_p)
        h_p = float(np.dot(w, F_pp)) + h_p_term2

        # Assemble (N + 2) x (N + 2) Newton step for (du, dp, dmu)
        B = np.column_stack([F_p, b])
        C = np.vstack([g_u, h_u])
        D = np.array([[g_p, 0.0], [h_p, 0.0]], dtype=np.float64)
        du, dy = solve_2bordered(J, B, C, D, F_aug, np.array([g, h], dtype=np.float64))
        u = np.asarray(u - du, dtype=np.float64)
        p = p - float(dy[0])
        mu = mu - float(dy[1])

        step_norm = float(np.sqrt(np.dot(du, du) + float(dy[0]) ** 2 + float(dy[1]) ** 2))
        if step_norm < tol:
            F_chk, J_chk, F_p_chk, _ = _eval_state(problem, u, p)
            g_chk, v, w = fold_test_function(J_chk, b, c, bordered_solver=solver)
            h_chk = float(np.dot(w, F_p_chk))
            res_norm = max(float(np.max(np.abs(F_chk + mu * b))) if F_chk.size > 0 else 0.0, abs(g_chk), abs(h_chk))
            if res_norm < tol * 10.0:
                converged = True
                break

    v_out = _normalize_real(v)
    wv = float(np.dot(w, v_out))
    w_out = np.asarray(w / wv, dtype=np.float64) if abs(wv) > 1e-14 else _normalize_real(w)

    return BifurcationPoint(
        kind="BP",
        u=u,
        p=p,
        omega=0.0,
        v=v_out,
        w=w_out,
        converged=converged,
        niterations=it,
        residual_norm=res_norm,
    )


def locate_hopf(
    problem: ProblemLike,
    u0: Array | None = None,
    p0: float | None = None,
    omega0: float | None = None,
    v0: Array | None = None,
    w0: Array | None = None,
    tol: float = 1e-10,
    max_iter: int = 30,
) -> BifurcationPoint:
    """
    Locate a Hopf Bifurcation (HP) via the minimally augmented complex bordered system.

    Solves the real ``(N + 2)``-dimensional system::

        F(u, p)             = 0
        Re(g(u, p, omega))  = 0
        Im(g(u, p, omega))  = 0

    for ``(u, p, omega)`` where ``g(u, p, omega) in C`` vanishes iff
    ``i * omega`` is an eigenvalue of ``(J(u, p), M)``. Uses exact O(1)
    adjoint gradients and block-bordered Newton steps for quadratic convergence.

    Parameters
    ----------
    problem
        Continuation problem.
    u0, p0
        Initial state and parameter guess.
    omega0
        Initial guess for Hopf frequency ``omega > 0``. If None, inferred from
        the eigenvalue with smallest ``|Re(lambda)|`` and ``Im(lambda) > 0``.
    v0, w0
        Optional complex right/left eigenvector guesses.
    tol
        Convergence tolerance.
    max_iter
        Maximum Newton iterations.

    Returns
    -------
    BifurcationPoint
        Localized Hopf point with ``kind="HP"``, positive ``omega``, and complex
        eigenvectors normalized so ``||v|| = 1`` and ``w^H M v = 1``.
    """
    u = np.asarray(problem.u if u0 is None else u0, dtype=np.float64).ravel().copy()
    p = float(problem.get_continuation_parameter() if p0 is None else p0)

    _, J0, _, M0 = _eval_state(problem, u, p)
    if omega0 is None:
        evals, _ = problem.eigen_solver.solve(J0, M0, k=problem.settings.neigs)
        imag_mask = np.abs(evals.imag) > 1e-6
        if not np.any(imag_mask):
            raise ValueError("Could not infer initial Hopf frequency omega0: no complex eigenvalues found.")
        cand = evals[imag_mask]
        best = cand[int(np.argmin(np.abs(cand.real)))]
        omega = abs(float(best.imag))
    else:
        omega = abs(float(omega0))

    if v0 is None or w0 is None:
        v_init, w_init = compute_null_vectors(J0, M0, omega=omega)
        c = v_init.copy() if v0 is None else np.asarray(v0, dtype=np.complex128).ravel()
        b = w_init.copy() if w0 is None else np.asarray(w0, dtype=np.complex128).ravel()
    else:
        c = np.asarray(v0, dtype=np.complex128).ravel()
        b = np.asarray(w0, dtype=np.complex128).ravel()
    c = _normalize_complex(c)
    b = _normalize_complex(b)

    converged = False
    res_norm = np.inf
    v = c.copy()
    w = b.copy()
    M = M0
    it = 0

    for it in range(1, max_iter + 1):
        F, J, F_p, M = _eval_state(problem, u, p)
        g, v, w = hopf_test_function(J, M, omega, b, c)
        res_norm = max(float(np.max(np.abs(F))) if F.size > 0 else 0.0, abs(g.real), abs(g.imag))
        if res_norm < tol:
            converged = True
            break

        # Exact O(1) complex gradients of g(u, p, omega):
        # g_omega = +i * w^H M v
        g_omega = 1j * complex(np.vdot(w, M.dot(v)))

        # g_p = -w^H (dJ/dp) v
        h_p = FD_EPS_CENTRAL * max(1.0, abs(p))
        J_pp = _eval_jacobian_at(problem, u, p + h_p)
        J_pm = _eval_jacobian_at(problem, u, p - h_p)
        dJdp_v = (np.asarray(J_pp.dot(v.real)) - np.asarray(J_pm.dot(v.real))) / (2.0 * h_p) + 1j * (
            np.asarray(J_pp.dot(v.imag)) - np.asarray(J_pm.dot(v.imag))
        ) / (2.0 * h_p)
        g_p = -complex(np.vdot(w, dJdp_v))

        # g_u = -(dJ/d(v_R) + i dJ/d(v_I))^T conj(w)  [4 real Jacobian evaluations total!]
        w_conj = w.conj()
        v_r = v.real
        v_i = v.imag
        u_scale = max(1.0, float(np.linalg.norm(u)))
        g_u = np.zeros(u.size, dtype=np.complex128)
        nr = float(np.linalg.norm(v_r))
        if nr > 1e-14:
            hr = 1e-6 * u_scale / nr
            J_rp = _eval_jacobian_at(problem, u + hr * v_r, p)
            J_rm = _eval_jacobian_at(problem, u - hr * v_r, p)
            g_u -= (np.asarray(J_rp.T.dot(w_conj)) - np.asarray(J_rm.T.dot(w_conj))) / (2.0 * hr)
        ni = float(np.linalg.norm(v_i))
        if ni > 1e-14:
            hi = 1e-6 * u_scale / ni
            J_ip = _eval_jacobian_at(problem, u + hi * v_i, p)
            J_im = _eval_jacobian_at(problem, u - hi * v_i, p)
            g_u -= 1j * (np.asarray(J_ip.T.dot(w_conj)) - np.asarray(J_im.T.dot(w_conj))) / (2.0 * hi)

        # Solve real (N + 2) x (N + 2) bordered Newton system for (du, dp, domega)
        B = np.column_stack([F_p, np.zeros_like(F_p)])
        C = np.vstack([g_u.real, g_u.imag])
        D = np.array([[g_p.real, g_omega.real], [g_p.imag, g_omega.imag]], dtype=np.float64)
        du, dy = solve_2bordered(J, B, C, D, F, np.array([g.real, g.imag], dtype=np.float64))
        u = np.asarray(u - du, dtype=np.float64)
        p = p - float(dy[0])
        omega = omega - float(dy[1])

        step_norm = float(np.sqrt(np.dot(du, du) + float(dy[0]) ** 2 + float(dy[1]) ** 2))
        if step_norm < tol:
            F_chk, J_chk, _, M_chk = _eval_state(problem, u, p)
            g_chk, v, w = hopf_test_function(J_chk, M_chk, omega, b, c)
            res_norm = max(float(np.max(np.abs(F_chk))) if F_chk.size > 0 else 0.0, abs(g_chk.real), abs(g_chk.imag))
            if res_norm < tol * 10.0:
                converged = True
                break

        # Refresh borders to track evolving eigenvectors
        if float(np.linalg.norm(v)) > 0.0 and float(np.linalg.norm(w)) > 0.0:
            c = _normalize_complex(v)
            b = _normalize_complex(w)

    # Ensure positive omega (conjugate eigenvectors if omega flipped negative)
    if omega < 0.0:
        omega = -omega
        v = np.asarray(v.conj(), dtype=np.complex128)
        w = np.asarray(w.conj(), dtype=np.complex128)

    # Normalize so ||v|| = 1 and <w, M v> = w^H M v = 1 (Kuznetsov convention)
    v_out = _normalize_complex(v)
    wMv = complex(np.vdot(w, M.dot(v_out)))
    w_out = np.asarray(w / wMv.conjugate(), dtype=np.complex128) if abs(wMv) > 1e-14 else _normalize_complex(w)

    return BifurcationPoint(
        kind="HP",
        u=u,
        p=p,
        omega=float(omega),
        v=v_out,
        w=w_out,
        converged=converged,
        niterations=it,
        residual_norm=res_norm,
    )
