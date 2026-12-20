"""Gauss-Legendre orthogonal collocation for periodic orbits, adaptive mesh redistribution, and Floquet multipliers."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import scipy.linalg
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from bice.core.derivatives import FD_EPS_CENTRAL, dense_fd_jacobian
from bice.core.types import Array, Matrix, RealArray

if TYPE_CHECKING:
    from bice.core.continuation_problem import ContinuationProblem, ParameterLens


def gauss_legendre_collocation_matrices(m: int) -> tuple[RealArray, RealArray, RealArray, np.ndarray, np.ndarray]:
    """
    Build reference-interval [0, 1] Gauss-Legendre collocation nodes, weights, and Lagrange matrices.

    Uses ``m + 1`` uniform stage nodes ``xi_k = k / m`` (``k = 0, ..., m``) and
    ``m`` Gauss-Legendre collocation points ``zeta_j in (0, 1)`` (achieving
    order ``2m`` superconvergence at mesh knots).

    Parameters
    ----------
    m
        Polynomial degree / number of Gauss-Legendre collocation points per
        mesh interval (typically 3–5; ``m = 4`` gives 8th-order accuracy).

    Returns
    -------
    tuple
        ``(xi, zeta, weights, L, D)`` where:
        - ``xi`` has shape ``(m + 1,)`` (stage nodes on ``[0, 1]``),
        - ``zeta`` has shape ``(m,)`` (Gauss-Legendre points on ``(0, 1)``),
        - ``weights`` has shape ``(m,)`` (quadrature weights summing to 1),
        - ``L`` has shape ``(m, m + 1)`` (interpolation matrix at ``zeta``),
        - ``D`` has shape ``(m, m + 1)`` (differentiation matrix at ``zeta``).
    """
    if m < 1:
        raise ValueError(f"Collocation degree m must be >= 1, got {m}.")

    xi = np.linspace(0.0, 1.0, m + 1, dtype=np.float64)
    gl_nodes, gl_weights = np.polynomial.legendre.leggauss(m)
    zeta = 0.5 * (gl_nodes + 1.0)
    weights = 0.5 * gl_weights

    # Barycentric weights for Lagrange interpolation on xi
    L = np.zeros((m, m + 1), dtype=np.float64)
    D = np.zeros((m, m + 1), dtype=np.float64)

    for k in range(m + 1):
        denom = 1.0
        for r in range(m + 1):
            if r != k:
                denom *= xi[k] - xi[r]
        for j in range(m):
            z = float(zeta[j])
            # L_k(z) = prod_{r != k} (z - xi_r) / denom
            val = 1.0
            for r in range(m + 1):
                if r != k:
                    val *= z - xi[r]
            L[j, k] = val / denom

            # L'_k(z) = sum_{s != k} prod_{r != k, s} (z - xi_r) / denom
            dval = 0.0
            for s in range(m + 1):
                if s == k:
                    continue
                prod_term = 1.0
                for r in range(m + 1):
                    if r != k and r != s:
                        prod_term *= z - xi[r]
                dval += prod_term
            D[j, k] = dval / denom

    return xi, zeta, weights, L, D


@dataclass
class PeriodicOrbitSolution:
    """Decoded periodic orbit state from an :class:`OrthogonalCollocationProblem`."""

    u_mesh: Array  # shape (ntst, m, N)
    T: float
    p: float
    mesh: RealArray  # shape (ntst + 1,) in [0, 1]
    t_stages: RealArray  # shape (ntst * m,) in [0, 1)


def periodic_qr_floquet_multipliers(
    propagators: list[np.ndarray],
    max_iter: int = 80,
    tol: float = 1e-11,
) -> Array:
    """
    Compute Floquet multipliers of ``Phi = P_{M-1} ... P_1 P_0`` via Periodic QR iteration.

    Avoids explicitly multiplying ``M`` propagators together (which overflows or
    underflows on stiff orbits) by maintaining orthonormal bases ``Q_i`` and
    accumulating upper-triangular factors ``R_i`` in periodic Schur form.

    Parameters
    ----------
    propagators
        List of ``(N, N)`` single-interval propagator matrices ``[P_0, ..., P_{M-1}]``.
    max_iter
        Maximum periodic QR sweeps.
    tol
        Convergence tolerance on subdiagonal norm.

    Returns
    -------
    Array
        Complex array of Floquet multipliers sorted by descending ``|mu|``.
    """
    M = len(propagators)
    N = propagators[0].shape[0]
    if N == 1:
        prod = complex(np.prod([complex(P[0, 0]) for P in propagators]))
        return cast(Array, np.array([prod], dtype=np.complex128))

    # For small N with well-scaled propagators, check if direct product is completely safe;
    # otherwise (or always via periodic QR) perform orthogonal periodic QR sweeps.
    # Start with Q_0 = I and perform periodic QR sweeps: P_i Q_i = Q_{i+1} R_i.
    Q0 = np.eye(N, dtype=np.float64)
    Rs: list[np.ndarray] = [np.empty((N, N), dtype=np.float64) for _ in range(M)]

    # Use shifted/unshifted orthogonal iteration to converge Q0 to real periodic Schur basis
    for _ in range(max_iter):
        Q = Q0
        for i in range(M):
            Q, R = np.linalg.qr(propagators[i] @ Q)
            Rs[i] = R
        # Check convergence of invariant subspace alignment
        # Product of R_i in this basis is quasi-upper-triangular (1x1 and 2x2 diagonal blocks)
        diff = float(np.linalg.norm(np.abs(Q0.T @ Q) - np.eye(N)))
        Q0 = Q
        if diff < tol:
            break

    # Extract eigenvalues block-by-block from the quasi-upper-triangular product of R_i
    # First check whether subdiagonal entries of the product are negligible (1x1 vs 2x2 real Schur blocks)
    # Build normalized product safely; if magnitudes are moderate, compute directly on the triangularized Rs!
    log_scales = [float(np.max(np.abs(R))) for R in Rs]
    total_log = float(np.sum([np.log10(max(s, 1e-300)) for s in log_scales]))
    if abs(total_log) < 120.0:
        # Moderate dynamic range: exact eigenvalues of the R_i product (preserves all complex conjugate pairs!)
        R_prod = np.eye(N, dtype=np.float64)
        for R in Rs:
            R_prod = R @ R_prod
        # Transform back: Q0^T (P_{M-1} ... P_0) Q0 = Q0^T Q_M R_{M-1} ... R_0
        # Note Q0 == Q_M at convergence, or generally similarity with Q_prev^T Q_M:
        Q_prev = Q0
        Q = Q_prev
        R_prod = np.eye(N, dtype=np.float64)
        for P in propagators:
            Q, R = np.linalg.qr(P @ Q)
            R_prod = R @ R_prod
        H = (Q_prev.T @ Q) @ R_prod
        eigs = scipy.linalg.eigvals(H)
        idx = np.argsort(np.abs(eigs))[::-1]
        return cast(Array, np.asarray(eigs[idx], dtype=np.complex128))

    # Extreme stiffness (|log10(prod)| >= 120): extract diagonal 1x1 / 2x2 blocks in log-space
    eigs_list: list[complex] = []
    k = 0
    while k < N:
        # Check if (k, k+1) forms a 2x2 complex block
        is_2x2 = False
        if k + 1 < N:
            sub_ratio = max(abs(R[k + 1, k]) / max(abs(R[k, k]), abs(R[k + 1, k + 1]), 1e-300) for R in Rs)
            is_2x2 = sub_ratio > 1e-6
        if is_2x2:
            B_prod = np.eye(2, dtype=np.float64)
            log_scale_2 = 0.0
            for R in Rs:
                blk = R[k : k + 2, k : k + 2]
                sc = float(np.max(np.abs(blk)))
                if sc > 0:
                    B_prod = (blk / sc) @ B_prod
                    log_scale_2 += np.log(sc)
            ev2 = scipy.linalg.eigvals(B_prod)
            scale_val = float(np.exp(np.clip(log_scale_2, -700.0, 700.0)))
            eigs_list.extend([complex(ev2[0]) * scale_val, complex(ev2[1]) * scale_val])
            k += 2
        else:
            sign_prod = 1.0
            log_mag = 0.0
            for R in Rs:
                d = float(R[k, k])
                if d == 0.0:
                    log_mag = -np.inf
                    break
                if d < 0.0:
                    sign_prod = -sign_prod
                log_mag += np.log(abs(d))
            val = 0.0 if not np.isfinite(log_mag) else sign_prod * float(np.exp(np.clip(log_mag, -700.0, 700.0)))
            eigs_list.append(complex(val))
            k += 1

    eigs_arr = np.asarray(eigs_list, dtype=np.complex128)
    idx = np.argsort(np.abs(eigs_arr))[::-1]
    return cast(Array, eigs_arr[idx])


class OrthogonalCollocationProblem:
    """
    Gauss-Legendre orthogonal collocation solver and continuation wrapper for periodic orbits.

    Discretizes the periodic boundary value problem::

        M du/dtau = T * F(u(tau), p),   u(0) = u(1),   tau in [0, 1]
        integral_0^1 <u(tau) - u_ref(tau), du_ref/dtau> dtau = 0

    on ``ntst`` mesh intervals with ``m`` Gauss-Legendre collocation points per
    interval (achieving order ``2m`` superconvergence at mesh knots). Provides:

    - Exact sparse almost-block-diagonal (ABD) Jacobian assembly
    - Exact interval propagators via local static condensation
    - Numerically stable Floquet multipliers via Periodic QR (small/medium ``N``)
      or matrix-free ARPACK (large sparse PDEs)
    - Russell-Christiansen adaptive mesh redistribution (:meth:`adapt_mesh`)
    - Direct conversion to :class:`ContinuationProblem` for pseudo-arclength continuation
    """

    def __init__(
        self,
        F: Callable[[Array, Any], Array],
        N: int,
        params: Any,
        param: str | ParameterLens | None = None,
        ntst: int = 20,
        m: int = 4,
        J: Callable[[Array, Any], Matrix] | None = None,
        M: Matrix | Callable[[Array, Any], Matrix] | None = None,
        dFdp: Callable[[Array, Any], Array] | None = None,
    ) -> None:
        """
        Initialize an OrthogonalCollocationProblem.

        Parameters
        ----------
        F
            Vector field ``F(u, params) -> Array`` of dimension ``N``.
        N
            State dimension of the underlying ODE/PDE.
        params
            Parameter container (scalar, ``dict``, :class:`ParameterSet`, etc.).
        param
            Active continuation parameter selector.
        ntst
            Number of mesh intervals on ``[0, 1]``.
        m
            Number of Gauss-Legendre collocation points per interval (default 4 -> order 8).
        J
            Optional Jacobian callback ``J(u, params) -> Matrix``. Defaults to central FD.
        M
            Optional mass matrix (defaults to identity).
        dFdp
            Optional parameter derivative callback ``dFdp(u, params) -> Array``.
        """
        from bice.core.continuation_problem import _resolve_lens

        self.F = F
        self.N = N
        self.J = J
        self.M = M
        self.dFdp = dFdp
        self.params: Any = params.copy() if hasattr(params, "copy") else params
        self.lens: ParameterLens = _resolve_lens(self.params, param)

        self.ntst = ntst
        self.m = m
        self.mesh: RealArray = np.linspace(0.0, 1.0, ntst + 1, dtype=np.float64)
        self.xi, self.zeta, self.gl_weights, self.L, self.D = gauss_legendre_collocation_matrices(m)

        # Reference orbit and derivative for the integral phase condition
        self.u_ref: Array = np.zeros(self.ndofs - 1, dtype=np.float64)
        self.du_ref: Array = np.zeros((ntst, m, N), dtype=np.float64)

    @property
    def ndofs(self) -> int:
        """Total number of unknowns: ``ntst * m * N + 1`` (stages + period T)."""
        return self.ntst * self.m * self.N + 1

    @property
    def h(self) -> RealArray:
        """Array of mesh interval lengths ``h_i = mesh[i+1] - mesh[i]``."""
        return np.diff(self.mesh)

    def stage_times(self) -> RealArray:
        """Return normalized times ``tau in [0, 1)`` of all ``ntst * m`` stage nodes."""
        h = self.h
        times = np.empty(self.ntst * self.m, dtype=np.float64)
        for i in range(self.ntst):
            times[i * self.m : (i + 1) * self.m] = self.mesh[i] + h[i] * self.xi[:-1]
        return times

    def pack_orbit(self, orbit_func: Callable[[float], Array] | Array, T: float) -> Array:
        """
        Build a collocation unknown vector ``U = [u_stages, T]`` from a callable or sampled array.

        Parameters
        ----------
        orbit_func
            Either a callable ``tau -> u(tau)`` for ``tau in [0, 1]`` or an
            array of shape ``(ntst * m, N)`` already evaluated at :meth:`stage_times`.
        T
            Initial period length.

        Returns
        -------
        Array
            Packed state vector of length ``ndofs``.
        """
        if callable(orbit_func):
            ts = self.stage_times()
            stages = np.vstack([np.asarray(orbit_func(float(t)), dtype=np.float64).ravel() for t in ts])
        else:
            stages = np.asarray(orbit_func, dtype=np.float64).reshape((self.ntst * self.m, self.N))
        U = np.append(stages.ravel(), float(T))
        self.update_phase_reference(U)
        return U

    def unpack_orbit(self, U: Array) -> PeriodicOrbitSolution:
        """Unpack flat vector ``U`` into structured :class:`PeriodicOrbitSolution`."""
        u_mesh = np.asarray(U[:-1], dtype=np.float64).reshape((self.ntst, self.m, self.N))
        return PeriodicOrbitSolution(
            u_mesh=u_mesh,
            T=float(U[-1]),
            p=self.lens.get(self.params),
            mesh=self.mesh.copy(),
            t_stages=self.stage_times(),
        )

    def _interval_stages(self, u_stages: np.ndarray, i: int) -> np.ndarray:
        """Return the ``(m + 1, N)`` stage values on interval ``i`` with periodic right endpoint."""
        next_i = (i + 1) % self.ntst
        return np.vstack([u_stages[i], u_stages[next_i, 0:1]])

    def update_phase_reference(self, U: Array) -> None:
        """Update the integral phase-condition reference orbit and its derivative at Gauss points."""
        u_stages = np.asarray(U[:-1], dtype=np.float64).reshape((self.ntst, self.m, self.N))
        self.u_ref = U[:-1].copy()
        h = self.h
        du_ref = np.empty((self.ntst, self.m, self.N), dtype=np.float64)
        for i in range(self.ntst):
            ui = self._interval_stages(u_stages, i)
            du_ref[i] = (self.D @ ui) / h[i]
        self.du_ref = du_ref

    def _mass_matrix(self, u_sample: Array, params: Any) -> Matrix:
        """Return the N x N mass matrix."""
        if self.M is None:
            return sp.eye(self.N, format="csr")
        if callable(self.M):
            return self.M(u_sample, params)
        return self.M

    def _jac_u(self, u_pt: Array, params: Any) -> Matrix:
        """Evaluate local N x N state Jacobian dF/du at u_pt."""
        if self.J is not None:
            return self.J(u_pt, params)
        return dense_fd_jacobian(lambda x: np.asarray(self.F(x, params), dtype=np.float64).ravel(), u_pt, method="central")

    def rhs(self, U: Array, params: Any | None = None) -> Array:
        """
        Evaluate the collocation residuals and integral phase condition.

        Parameters
        ----------
        U
            Packed unknown vector ``[u_stages, T]`` of length ``ndofs``.
        params
            Optional parameter container (defaults to ``self.params``).

        Returns
        -------
        Array
            Residual vector of length ``ndofs``.
        """
        p_obj = self.params if params is None else params
        T = float(U[-1])
        u_stages = np.asarray(U[:-1], dtype=np.float64).reshape((self.ntst, self.m, self.N))
        u_ref_stages = self.u_ref.reshape((self.ntst, self.m, self.N))
        h = self.h
        M = self._mass_matrix(u_stages[0, 0], p_obj)

        res = np.zeros(self.ndofs, dtype=np.float64)
        phase_res = 0.0
        for i in range(self.ntst):
            ui = self._interval_stages(u_stages, i)
            ui_ref = self._interval_stages(u_ref_stages, i)
            u_col = self.L @ ui  # (m, N)
            u_ref_col = self.L @ ui_ref  # (m, N)
            du_col = (self.D @ ui) / h[i]  # (m, N)

            for j in range(self.m):
                f_val = np.asarray(self.F(u_col[j], p_obj), dtype=np.float64).ravel()
                r_ij = T * f_val - np.asarray(M.dot(du_col[j]), dtype=np.float64).ravel()
                idx = (i * self.m + j) * self.N
                res[idx : idx + self.N] = r_ij
                phase_res += h[i] * float(self.gl_weights[j]) * float(np.dot(u_col[j] - u_ref_col[j], self.du_ref[i, j]))

        res[-1] = phase_res
        return res

    def jacobian(self, U: Array, params: Any | None = None) -> sp.csr_matrix:
        """
        Assemble the exact sparse almost-block-diagonal (ABD) collocation Jacobian.

        Parameters
        ----------
        U
            Packed unknown vector ``[u_stages, T]``.
        params
            Optional parameter container.

        Returns
        -------
        sp.csr_matrix
            Sparse ``(ndofs, ndofs)`` Jacobian matrix.
        """
        p_obj = self.params if params is None else params
        T = float(U[-1])
        u_stages = np.asarray(U[:-1], dtype=np.float64).reshape((self.ntst, self.m, self.N))
        h = self.h
        M = sp.csr_matrix(self._mass_matrix(u_stages[0, 0], p_obj))
        N, m, ntst = self.N, self.m, self.ntst

        rows_list: list[np.ndarray] = []
        cols_list: list[np.ndarray] = []
        data_list: list[np.ndarray] = []

        phase_row = np.zeros(self.ndofs - 1, dtype=np.float64)
        dT_col = np.zeros(self.ndofs - 1, dtype=np.float64)

        for i in range(ntst):
            ui = self._interval_stages(u_stages, i)
            u_col = self.L @ ui
            # Column start indices in U for local stages k = 0, ..., m
            col_starts = [((i * m + k) * N) if k < m else (((i + 1) % ntst) * m * N) for k in range(m + 1)]

            for j in range(m):
                row_start = (i * m + j) * N
                f_val = np.asarray(self.F(u_col[j], p_obj), dtype=np.float64).ravel()
                dT_col[row_start : row_start + N] = f_val

                J_ij = sp.csr_matrix(self._jac_u(u_col[j], p_obj))
                w_ij = h[i] * float(self.gl_weights[j])
                for k in range(m + 1):
                    # Block (j, k) = T * L[j, k] * J_ij - (D[j, k] / h[i]) * M
                    blk = (T * self.L[j, k]) * J_ij - (self.D[j, k] / h[i]) * M
                    blk_coo = blk.tocoo()
                    if blk_coo.nnz > 0:
                        rows_list.append(blk_coo.row + row_start)
                        cols_list.append(blk_coo.col + col_starts[k])
                        data_list.append(blk_coo.data)
                    # Phase row contribution: w_ij * L[j, k] * du_ref[i, j]
                    cs = col_starts[k]
                    phase_row[cs : cs + N] += w_ij * self.L[j, k] * self.du_ref[i, j]

        # Append d/dT column (last column, rows 0 .. ndofs-2)
        nz_T = np.flatnonzero(dT_col)
        if nz_T.size > 0:
            rows_list.append(nz_T)
            cols_list.append(np.full(nz_T.size, self.ndofs - 1, dtype=np.intp))
            data_list.append(dT_col[nz_T])

        # Append phase condition row (last row, cols 0 .. ndofs-2)
        nz_ph = np.flatnonzero(phase_row)
        if nz_ph.size > 0:
            rows_list.append(np.full(nz_ph.size, self.ndofs - 1, dtype=np.intp))
            cols_list.append(nz_ph)
            data_list.append(phase_row[nz_ph])

        all_rows = np.concatenate(rows_list) if rows_list else np.array([], dtype=np.intp)
        all_cols = np.concatenate(cols_list) if cols_list else np.array([], dtype=np.intp)
        all_data = np.concatenate(data_list) if data_list else np.array([], dtype=np.float64)
        return sp.csr_matrix((all_data, (all_rows, all_cols)), shape=(self.ndofs, self.ndofs))

    def interval_propagators(self, U: Array, params: Any | None = None) -> list[np.ndarray]:
        """
        Compute the exact ``(N, N)`` single-interval Gauss-Legendre propagators ``[P_0, ..., P_{ntst-1}]``.

        Each propagator ``P_i`` maps ``delta u_{i, 0} -> delta u_{i+1, 0}`` by
        statically condensing the ``m - 1`` internal collocation stages on
        interval ``i`` (preserving exact order ``2m`` superconvergence).
        """
        p_obj = self.params if params is None else params
        T = float(U[-1])
        u_stages = np.asarray(U[:-1], dtype=np.float64).reshape((self.ntst, self.m, self.N))
        h = self.h
        M_dense = self._mass_matrix(u_stages[0, 0], p_obj)
        M_d = M_dense.toarray() if isinstance(M_dense, sp.spmatrix) else np.asarray(M_dense, dtype=np.float64)
        N, m = self.N, self.m

        propagators: list[np.ndarray] = []
        for i in range(self.ntst):
            ui = self._interval_stages(u_stages, i)
            u_col = self.L @ ui
            # Linearized collocation on interval i: A_i * du_{i,0} + W_i * [du_{i,1..m-1}, du_{i+1,0}] = 0
            A_i = np.empty((m * N, N), dtype=np.float64)
            W_i = np.empty((m * N, m * N), dtype=np.float64)
            for j in range(m):
                J_ij = self._jac_u(u_col[j], p_obj)
                J_d = J_ij.toarray() if isinstance(J_ij, sp.spmatrix) else np.asarray(J_ij, dtype=np.float64)
                r0, r1 = j * N, (j + 1) * N
                A_i[r0:r1, :] = (T * self.L[j, 0]) * J_d - (self.D[j, 0] / h[i]) * M_d
                for k in range(1, m + 1):
                    c0, c1 = (k - 1) * N, k * N
                    W_i[r0:r1, c0:c1] = (T * self.L[j, k]) * J_d - (self.D[j, k] / h[i]) * M_d
            X_i = scipy.linalg.solve(W_i, -A_i)
            propagators.append(np.asarray(X_i[-N:, :], dtype=np.float64))
        return propagators

    def monodromy_operator(self, U: Array, params: Any | None = None) -> spla.LinearOperator:
        """
        Build a matrix-free ``LinearOperator`` for the monodromy map ``Phi(T)``.

        Uses sparse LU factorizations of each interval's local ``m N x m N``
        collocation block so large PDE orbits never assemble dense ``N x N``
        monodromy matrices.
        """
        p_obj = self.params if params is None else params
        T = float(U[-1])
        u_stages = np.asarray(U[:-1], dtype=np.float64).reshape((self.ntst, self.m, self.N))
        h = self.h
        M_sp = sp.csc_matrix(self._mass_matrix(u_stages[0, 0], p_obj))
        N, m = self.N, self.m

        A_mats: list[sp.csc_matrix] = []
        W_solvers: list[spla.SuperLU] = []
        for i in range(self.ntst):
            ui = self._interval_stages(u_stages, i)
            u_col = self.L @ ui
            A_rows: list[sp.csc_matrix] = []
            W_grid: list[list[sp.csc_matrix]] = []
            for j in range(m):
                J_ij = sp.csc_matrix(self._jac_u(u_col[j], p_obj))
                A_rows.append(sp.csc_matrix((T * self.L[j, 0]) * J_ij - (self.D[j, 0] / h[i]) * M_sp))
                row_blks = [sp.csc_matrix((T * self.L[j, k]) * J_ij - (self.D[j, k] / h[i]) * M_sp) for k in range(1, m + 1)]
                W_grid.append(row_blks)
            A_mats.append(sp.vstack(A_rows, format="csc"))
            W_solvers.append(spla.splu(sp.bmat(W_grid, format="csc")))

        def matvec(v: Array) -> Array:
            w = np.asarray(v, dtype=np.float64).ravel()
            for A_i, W_lu in zip(A_mats, W_solvers):
                sol = W_lu.solve(-A_i.dot(w))
                w = np.asarray(sol[-N:], dtype=np.float64)
            return w

        return spla.LinearOperator(shape=(N, N), matvec=matvec, dtype=np.float64)

    def floquet_multipliers(self, U: Array, params: Any | None = None, k: int = 20) -> Array:
        """
        Compute Floquet multipliers of the periodic orbit sorted by descending ``|mu|``.

        Uses numerically stable Periodic QR decomposition of the condensed
        interval propagators for ``N <= 80``, and matrix-free ARPACK on
        :meth:`monodromy_operator` for large sparse systems.
        """
        k_req = min(k, self.N)
        if self.N <= 80 or k_req >= self.N - 1:
            props = self.interval_propagators(U, params)
            eigs = periodic_qr_floquet_multipliers(props)
            return eigs[:k_req]

        op = self.monodromy_operator(U, params)
        evals, _ = spla.eigs(op, k=k_req, which="LM")
        idx = np.argsort(np.abs(evals))[::-1]
        return cast(Array, np.asarray(evals[idx], dtype=np.complex128))

    def floquet_eigenfunction(
        self,
        U: Array,
        target_multiplier: complex = -1.0,
        params: Any | None = None,
    ) -> tuple[complex, Array]:
        """
        Compute the Floquet eigenfunction ``v(tau)`` at all collocation stages for a target multiplier.

        Particularly useful for Period-Doubling (``target_multiplier = -1.0``)
        and Branch Point of Cycles (``target_multiplier = +1.0``) branch switching.

        Returns
        -------
        tuple[complex, Array]
            ``(multiplier, v_stages)`` where ``v_stages`` has shape ``(ntst * m, N)``.
        """
        p_obj = self.params if params is None else params
        props = self.interval_propagators(U, params=p_obj)
        Phi = np.eye(self.N, dtype=np.float64)
        for P in props:
            Phi = P @ Phi
        evals, evecs = scipy.linalg.eig(Phi)
        idx = int(np.argmin(np.abs(evals - target_multiplier)))
        mu_found = complex(evals[idx])
        v0 = np.asarray(evecs[:, idx], dtype=np.complex128)
        v0 = v0 / np.linalg.norm(v0)

        # Propagate v0 through all internal stages of every interval
        T = float(U[-1])
        u_stages = np.asarray(U[:-1], dtype=np.float64).reshape((self.ntst, self.m, self.N))
        h = self.h
        M_raw = self._mass_matrix(u_stages[0, 0], p_obj)
        M_d = M_raw.toarray() if isinstance(M_raw, sp.spmatrix) else np.asarray(M_raw, dtype=np.float64)
        N, m = self.N, self.m

        v_stages = np.zeros((self.ntst, m, N), dtype=np.complex128)
        v_curr = v0.copy()
        for i in range(self.ntst):
            v_stages[i, 0] = v_curr
            ui = self._interval_stages(u_stages, i)
            u_col = self.L @ ui
            A_i = np.empty((m * N, N), dtype=np.complex128)
            W_i = np.empty((m * N, m * N), dtype=np.complex128)
            for j in range(m):
                J_ij = self._jac_u(u_col[j], p_obj)
                J_d = J_ij.toarray() if isinstance(J_ij, sp.spmatrix) else np.asarray(J_ij, dtype=np.float64)
                r0, r1 = j * N, (j + 1) * N
                A_i[r0:r1, :] = (T * self.L[j, 0]) * J_d - (self.D[j, 0] / h[i]) * M_d
                for k in range(1, m + 1):
                    c0, c1 = (k - 1) * N, k * N
                    W_i[r0:r1, c0:c1] = (T * self.L[j, k]) * J_d - (self.D[j, k] / h[i]) * M_d
            sol = scipy.linalg.solve(W_i, -A_i @ v_curr)
            for k in range(1, m):
                v_stages[i, k] = sol[(k - 1) * N : k * N]
            v_curr = sol[-N:]

        # Normalize eigenfunction
        flat = v_stages.reshape((self.ntst * m, N))
        nrm = float(np.linalg.norm(flat))
        if nrm > 0:
            flat = flat / nrm
        return mu_found, cast(Array, flat)

    def evaluate_orbit(self, U: Array, tau_points: RealArray) -> Array:
        """Evaluate the piecewise degree-``m`` Lagrange interpolant of ``U`` at arbitrary ``tau in [0, 1]``."""
        u_stages = np.asarray(U[:-1], dtype=np.float64).reshape((self.ntst, self.m, self.N))
        h = self.h
        out = np.empty((len(tau_points), self.N), dtype=np.float64)
        for idx, tau_raw in enumerate(tau_points):
            tau = float(tau_raw) % 1.0
            i = int(np.searchsorted(self.mesh, tau, side="right")) - 1
            i = max(0, min(i, self.ntst - 1))
            s = (tau - self.mesh[i]) / h[i]
            ui = self._interval_stages(u_stages, i)
            # Evaluate degree-m Lagrange basis at local coordinate s in [0, 1]
            weights_s = np.ones(self.m + 1, dtype=np.float64)
            for k in range(self.m + 1):
                for r in range(self.m + 1):
                    if r != k:
                        weights_s[k] *= (s - self.xi[r]) / (self.xi[k] - self.xi[r])
            out[idx] = weights_s @ ui
        return out

    def adapt_mesh(self, U: Array, new_ntst: int | None = None) -> Array:
        """
        Redistribute mesh knots to equidistribute the Russell-Christiansen error monitor.

        Estimates the ``(m + 1)``-th derivative from jumps in the ``m``-th
        derivative across adjacent intervals, redistributes mesh intervals to
        equidistribute ``monitor^(1 / (m + 1))``, and interpolates ``U`` onto
        the adapted mesh via exact degree-``m`` Lagrange polynomials.

        Parameters
        ----------
        U
            Current packed state ``[u_stages, T]``.
        new_ntst
            Optional new number of mesh intervals (defaults to ``self.ntst``).

        Returns
        -------
        Array
            Re-interpolated packed state vector on the adapted mesh.
        """
        u_stages = np.asarray(U[:-1], dtype=np.float64).reshape((self.ntst, self.m, self.N))
        T = float(U[-1])
        h = self.h
        ntst_old = self.ntst

        # Compute constant m-th derivative on each interval via finite differences of stage polynomial
        # On [0, 1] with uniform xi_k = k/m, the m-th derivative is m! * m^m * sum_k (-1)^(m-k) C(m,k) u_k / h_i^m
        from math import comb, factorial

        coeffs = np.array([((-1) ** (self.m - k)) * comb(self.m, k) for k in range(self.m + 1)], dtype=np.float64)
        scale_m = float(factorial(self.m)) * (self.m**self.m)
        dm = np.empty((ntst_old, self.N), dtype=np.float64)
        for i in range(ntst_old):
            ui = self._interval_stages(u_stages, i)
            dm[i] = (scale_m / (h[i] ** self.m)) * (coeffs @ ui)

        # Estimate (m + 1)-th derivative from centered jumps between adjacent intervals
        monitor = np.empty(ntst_old, dtype=np.float64)
        for i in range(ntst_old):
            ip = (i + 1) % ntst_old
            im = (i - 1) % ntst_old
            jump_r = float(np.linalg.norm(dm[ip] - dm[i])) / (0.5 * (h[ip] + h[i]))
            jump_l = float(np.linalg.norm(dm[i] - dm[im])) / (0.5 * (h[i] + h[im]))
            err_density = 0.5 * (jump_r + jump_l)
            # Floor prevents zero-density collapse in flat regions (AUTO regularization)
            monitor[i] = (err_density ** (1.0 / (self.m + 1.0))) + 1e-3

        # Cumulative integral of monitor over [0, 1]
        cum = np.concatenate(([0.0], np.cumsum(monitor * h)))
        cum /= cum[-1]

        ntst_new = self.ntst if new_ntst is None else new_ntst
        targets = np.linspace(0.0, 1.0, ntst_new + 1, dtype=np.float64)
        new_mesh = np.interp(targets, cum, self.mesh)
        new_mesh[0] = 0.0
        new_mesh[-1] = 1.0

        # Evaluate old polynomial interpolant at the new stage times
        new_h = np.diff(new_mesh)
        new_stage_times = np.empty(ntst_new * self.m, dtype=np.float64)
        for i in range(ntst_new):
            new_stage_times[i * self.m : (i + 1) * self.m] = new_mesh[i] + new_h[i] * self.xi[:-1]
        new_stages = self.evaluate_orbit(U, new_stage_times)

        self.ntst = ntst_new
        self.mesh = new_mesh
        U_new = np.append(new_stages.ravel(), T)
        self.update_phase_reference(U_new)
        return U_new

    def to_continuation_problem(
        self,
        U0: Array,
        norm: Callable[[Array, Any], float] | None = None,
    ) -> ContinuationProblem:
        """
        Wrap this collocation solver in a :class:`ContinuationProblem` for pseudo-arclength continuation.

        Automatically updates the phase reference after each step via a thin
        continuation-ready wrapper and supplies the exact sparse ABD Jacobian
        and optional exact ``dFdp``.

        Parameters
        ----------
        U0
            Initial packed state ``[u_stages, T]``.
        norm
            Optional custom norm (defaults to L2 orbit norm ``sqrt(int_0^1 ||u(tau)||^2 dtau)``).

        Returns
        -------
        ContinuationProblem
            Ready-to-continue periodic orbit problem.
        """
        from bice.core.continuation_problem import ContinuationProblem

        self.update_phase_reference(U0)

        def default_norm(U: Array, p_obj: Any) -> float:
            u_stages = np.asarray(U[:-1], dtype=np.float64).reshape((self.ntst, self.m, self.N))
            h = self.h
            total = 0.0
            for i in range(self.ntst):
                ui = self._interval_stages(u_stages, i)
                u_col = self.L @ ui
                for j in range(self.m):
                    total += h[i] * float(self.gl_weights[j]) * float(np.dot(u_col[j], u_col[j]))
            return float(np.sqrt(total))

        dFdp_cb: Callable[[Array, Any], Array] | None = None
        if self.dFdp is not None:
            user_dfdp = self.dFdp

            def _col_dfdp(U: Array, p_obj: Any) -> Array:
                T = float(U[-1])
                u_stages = np.asarray(U[:-1], dtype=np.float64).reshape((self.ntst, self.m, self.N))
                out = np.zeros(self.ndofs, dtype=np.float64)
                for i in range(self.ntst):
                    ui = self._interval_stages(u_stages, i)
                    u_col = self.L @ ui
                    for j in range(self.m):
                        idx = (i * self.m + j) * self.N
                        out[idx : idx + self.N] = T * np.asarray(user_dfdp(u_col[j], p_obj), dtype=np.float64).ravel()
                return out

            dFdp_cb = _col_dfdp
        else:
            # Central FD in active parameter on the underlying F (avoids redundant phase evals)
            def _col_dfdp_fd(U: Array, p_obj: Any) -> Array:
                p_val = self.lens.get(p_obj)
                hp = FD_EPS_CENTRAL * max(1.0, abs(p_val))
                p_plus = self.lens.with_value(p_obj, p_val + hp)
                p_minus = self.lens.with_value(p_obj, p_val - hp)
                return cast(Array, (self.rhs(U, p_plus) - self.rhs(U, p_minus)) / (2.0 * hp))

            dFdp_cb = _col_dfdp_fd

        prob = ContinuationProblem(
            F=self.rhs,
            u0=U0,
            params=self.params,
            param=self.lens,
            J=self.jacobian,
            dFdp=dFdp_cb,
            norm=norm if norm is not None else default_norm,
        )
        prob.settings.neigs = 0  # Orbit stability uses Floquet multipliers, not collocation Jacobian eigenvalues
        return prob
