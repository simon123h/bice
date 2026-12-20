"""Solver implementations (Newton, Eigenvalues)."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any, Literal, cast

import numpy as np
import scipy.linalg
import scipy.optimize
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .profiling import profile
from .types import Array, Matrix


class AbstractNewtonSolver:
    """
    Abstract base class for all Newton solvers.

    Newton solver find the root a (possibly high-dimensional, nonlinear)
    function f(u) = 0 using a stepping procedure. An initial guess u0 for
    the solution needs to be supplied. Also giving the Jacobian J = df/du
    will speed up the computation and is even required for some solvers.
    """

    def __init__(self) -> None:
        """Initialize the AbstractNewtonSolver."""
        #: maximum number of steps during solve
        self.max_iterations = 100
        #: absolute convergence tolerance for norm or residuals
        self.convergence_tolerance = 6e-6
        #: how verbose should the solving be? 0 = quiet, larger numbers = print more
        #: details
        self.verbosity = 0
        # internal storage for the number of iterations taken during last solve
        self._iteration_count: int | None = None

    def solve(
        self,
        f: Callable[[Array], Array],
        u0: Array,
        jac: Callable[[Array], Matrix] | None = None,
    ) -> Array:
        """
        Solve the system f(u) = 0 with the initial guess u0 and the Jacobian jac(u).

        Parameters
        ----------
        f
            The function to find the root of.
        u0
            The initial guess.
        jac
            The Jacobian of the function.

        Raises
        ------
        NotImplementedError
            This is an abstract base class.
        """
        raise NotImplementedError("'AbstractNewtonSolver' is an abstract base class - do not use for actual solving!")

    @property
    def niterations(self) -> int | None:
        """
        Return the number of iterations taken in the last Newton solve.

        Returns
        -------
        int or None
            The number of iterations.
        """
        return self._iteration_count

    def norm(self, residuals: Array) -> float:
        """
        Return the norm used for checking the residuals for convergence.

        Parameters
        ----------
        residuals
            The residuals vector.

        Returns
        -------
        float
            The norm of the residuals.
        """
        if residuals.size == 0:
            return 0.0
        return float(np.max(np.abs(residuals)))

    def throw_no_convergence_error(self, res: float | None = None) -> None:
        """
        Throw an error when the solver failed to converge.

        Parameters
        ----------
        res
            The residual value at the time of failure.

        Raises
        ------
        np.linalg.LinAlgError
            Always raised to indicate non-convergence.
        """
        msg = ""
        if res is not None:
            msg += f" Max. residuals: {res:.2e}"
        if self.niterations is not None:
            msg += f" after {self.niterations} iterations"
        name = type(self).__name__
        raise np.linalg.LinAlgError(f"{name} did not converge!{msg}")


class MyNewtonSolver(AbstractNewtonSolver):
    """Reference implementation of a simple 'text book' Newton solver."""

    @profile
    def solve(
        self,
        f: Callable[[Array], Array],
        u0: Array,
        jac: Callable[[Array], Matrix] | None = None,
    ) -> Array:
        """
        Solve the system using a custom Newton iteration.

        Parameters
        ----------
        f
            The function to find the root of.
        u0
            The initial guess.
        jac
            The Jacobian of the function.

        Returns
        -------
        The solution vector.
        """
        if jac is None:
            raise ValueError("MyNewtonSolver requires a Jacobian callable")
        self._iteration_count = 0
        u = u0.copy()
        err: float = 0.0
        while self._iteration_count < self.max_iterations:
            # do a classical Newton step
            J = jac(u)
            if sp.issparse(J):
                du = sp.linalg.spsolve(J, f(u))
            else:
                du = np.linalg.solve(J, f(u))
            u -= du
            self._iteration_count += 1
            # calculate the norm of the residuals
            err = self.norm(f(u))
            # print some info on the step, if desired
            if self.verbosity > 1:
                print(f"Newton step #{self._iteration_count}, max. residuals: {err:.2e}")
            # if system converged to new solution, return solution
            if err < self.convergence_tolerance:
                if self.verbosity > 0:
                    print(
                        "MyNewtonSolver solver converged after",
                        self._iteration_count,
                        "iterations, error:",
                        err,
                    )
                return u
        # if we didn't converge, throw an error
        self.throw_no_convergence_error(err)
        return u


class NewtonSolver(AbstractNewtonSolver):
    """
    A Newton solver that uses scipy.optimize.root for solving.

    The method (algorithm) to be used can be adjusted with the attribute 'method'.
    NOTE: does not work with sparse Jacobians, but converts it to a dense matrix
    instead!
    """

    def __init__(self) -> None:
        """Initialize the NewtonSolver."""
        super().__init__()
        #: choose from the different methods of scipy.optimize.root
        #: NOTE: method = "krylov" might be faster, but then we can use
        #: NewtonKrylovSolver directly
        self.method = "hybr"

    @profile
    def solve(
        self,
        f: Callable[[Array], Array],
        u0: Array,
        jac: Callable[[Array], Matrix] | None = None,
    ) -> Array:
        """
        Solve using scipy.optimize.root.

        Parameters
        ----------
        f
            The function.
        u0
            Initial guess.
        jac
            The Jacobian (optional).

        Returns
        -------
        The solution vector.
        """
        # methods that do not use the Jacobian, but use an approximation
        inexact_methods = [
            "krylov",
            "broyden1",
            "broyden2",
            "diagbroyden",
            "anderson",
            "linearmixing",
            "excitingmixing",
        ]
        # check if Jacobian is required by the method
        if jac is None or self.method in inexact_methods:
            my_jac = None
        else:

            def jac_wrapper(u: Array) -> Array:
                # wrapper for the Jacobian
                # sparse matrices are not supported by scipy's root method :-/
                # convert to dense
                assert jac is not None
                j = jac(u)
                if isinstance(j, sp.spmatrix):
                    return np.asarray(j.toarray())
                return np.asarray(j)

            my_jac = jac_wrapper
        # solve!
        opt_result = scipy.optimize.root(f, u0, jac=my_jac, method=self.method)
        # fetch number of iterations, residuals and status
        err = self.norm(opt_result.fun)
        self._iteration_count = opt_result.nit if "nit" in opt_result.keys() else opt_result.nfev
        # if we didn't converge, throw an error
        if not opt_result.success:
            self.throw_no_convergence_error(err)
        if self.verbosity > 0:
            print(
                "NewtonSolver converged after",
                self._iteration_count,
                "iterations, error:",
                err,
            )
        return np.asarray(opt_result.x)


class NewtonKrylovSolver(AbstractNewtonSolver):
    """
    Newton solver using the Krylov subspace method for Jacobian approximation.

    If provided, the known Jacobian is inverted: M = J^-1 and then M*J*a = M*b
    is solved instead of J*a = b, because M*J is likely closer to the identity.
    """

    def __init__(self) -> None:
        """Initialize the NewtonKrylovSolver."""
        super().__init__()
        #: Let the Krylov method approximate the Jacobian or use the one provided by
        #: the equation (FD or analytical)?
        self.approximate_jacobian = True

    @profile
    def solve(
        self,
        f: Callable[[Array], Array],
        u0: Array,
        jac: Callable[[Array], Matrix] | None = None,
    ) -> Array:
        """
        Solve using Krylov subspace method.

        Parameters
        ----------
        f
            The function.
        u0
            Initial guess.
        jac
            The Jacobian (optional).

        Returns
        -------
        The solution vector.
        """
        # some options
        options: dict[str, Any] = {
            "disp": self.verbosity > 1,  # print the results of each step?
            "maxiter": self.max_iterations,
            "fatol": self.convergence_tolerance,
        }
        # the inverse of the Jacobian M = J^-1 at initial guess u
        # increases performance of the krylov method
        if jac is not None and not self.approximate_jacobian:
            # compute incomplete LU decomposition of Jacobian
            J = jac(u0)
            J_ilu = sp.linalg.spilu(sp.csc_matrix(J))
            M = sp.linalg.LinearOperator(shape=J.shape, matvec=J_ilu.solve)
            options.update({"jac_options": {"inner_M": M}})

        # solve!
        opt_result = scipy.optimize.root(f, u0, method="krylov", options=options)
        # fetch number of iterations, residuals and status
        err = self.norm(opt_result.fun)
        self._iteration_count = opt_result.nit
        # if we didn't converge, throw an error
        if not opt_result.success:
            self.throw_no_convergence_error(err)
        if self.verbosity > 0:
            print(
                "NewtonKrylovSolver converged after",
                self._iteration_count,
                "iterations, error:",
                err,
            )
        # return the result vector
        return np.asarray(opt_result.x)


class EigenSolver:
    """
    Eigensolver for standard and generalized eigenproblems ``A x = lambda M x``.

    Supports direct dense solving for small systems and three iterative ARPACK
    strategies for large sparse systems:

    - ``"shift_invert"``: shift-invert ARPACK around ``self.shift`` (fast for
      steady bifurcations near ``sigma = 0``).
    - ``"cayley"``: symmetric/generalized Cayley transform
      ``(A - sigma M)^{-1} (A - mu M)`` which maps the entire right half-plane
      outside the unit circle (reliably captures high-frequency Hopf pairs and
      unstable modes missed by ``sigma = 0`` shift-invert, while mapping
      infinite DAE eigenvalues to ``theta = 1`` for clean filtering).
    - ``"multi_shift"``: merges and deduplicates shift-invert spectra across
      multiple complex or real shifts in ``self.shifts``.
    """

    def __init__(self) -> None:
        """Initialize the EigenSolver."""
        #: Iterative eigensolver strategy: "shift_invert", "cayley", or "multi_shift"
        self.method: Literal["shift_invert", "cayley", "multi_shift"] = "shift_invert"
        #: Shift used for shift-invert mode
        self.shift: float | complex = 0.0
        #: Positive pole sigma > 0 for Cayley transform (A - sigma M)^-1 (A - mu M)
        self.cayley_sigma: float = 1.0
        #: Negative shift mu < 0 for Cayley transform
        self.cayley_mu: float = -1.0
        #: List of shifts used when method == "multi_shift"
        self.shifts: list[float | complex] = [0.0]
        #: Use a deterministic starting vector v0 for reproducible ARPACK results
        self.deterministic_v0: bool = True
        #: Threshold above which finite eigenvalues are treated as spurious DAE infinities
        self.max_eigenvalue_magnitude: float = 1e10
        #: results of the latest eigenvalue computation
        self.latest_eigenvalues: Array | None = None
        #: results of the latest eigenvector computation
        self.latest_eigenvectors: Array | None = None
        #: convergence tolerance of the eigensolver
        self.tol: float = 1e-8

    def _starting_vector(self, n: int) -> Array | None:
        """Return a deterministic non-symmetric starting vector for ARPACK."""
        if not self.deterministic_v0:
            return None
        # Non-symmetric deterministic vector overlaps both even and odd modes
        return np.asarray(1.0 + 0.3 * np.cos(0.7 * np.arange(n, dtype=np.float64)), dtype=np.float64)

    def _solve_cayley(self, A: Matrix, M: Matrix | None, k: int) -> tuple[Array, Array]:
        """Compute rightmost eigenvalues via the Cayley transform (A - sigma M)^{-1} (A - mu M)."""
        N = A.shape[0]
        A_csc = sp.csc_matrix(A)
        M_csc = sp.eye(N, format="csc") if M is None else sp.csc_matrix(M)

        sigma = self.cayley_sigma
        mu = self.cayley_mu
        if sigma <= mu:
            raise ValueError(f"Cayley transform requires cayley_sigma ({sigma}) > cayley_mu ({mu}).")

        lhs_lu = spla.splu(sp.csc_matrix(A_csc - sigma * M_csc))
        rhs_mat = sp.csc_matrix(A_csc - mu * M_csc)

        def matvec(v: Array) -> Array:
            return np.asarray(lhs_lu.solve(rhs_mat.dot(v)))

        cayley_op = spla.LinearOperator(shape=(N, N), matvec=matvec, dtype=np.float64)

        # Count zero rows of M (algebraic DAE constraints map to theta = 1) so we request enough modes
        M_csr = sp.csr_matrix(M_csc)
        n_dae = int(np.sum(np.diff(M_csr.indptr) == 0))
        k_req = min(k + n_dae + 2, N - 2)
        if k_req < 1:
            A_dense = A_csc.toarray()
            M_dense = M_csc.toarray()
            evals, evecs = scipy.linalg.eig(A_dense, M_dense)
            return np.asarray(evals), np.asarray(evecs)

        thetas, evecs = spla.eigs(cayley_op, k=k_req, which="LM", tol=self.tol, v0=self._starting_vector(N))
        # Filter out infinite eigenvalues (theta == 1)
        valid = np.abs(thetas - 1.0) > 1e-8
        thetas = thetas[valid]
        evecs = evecs[:, valid]
        evals = (sigma * thetas - mu) / (thetas - 1.0)
        return np.asarray(evals), np.asarray(evecs)

    def _solve_multi_shift(self, A: Matrix, M: Matrix | None, k: int) -> tuple[Array, Array]:
        """Compute eigenvalues across multiple shifts and deduplicate by tolerance."""
        N = A.shape[0]
        v0 = self._starting_vector(N)
        all_evals: list[complex] = []
        all_evecs: list[Array] = []
        shifts = self.shifts if self.shifts else [self.shift]
        k_per_shift = min(k, N - 2)
        for s in shifts:
            ev, vec = spla.eigs(A, k=k_per_shift, M=M, sigma=s, which="LM", tol=self.tol, v0=v0)
            for lam, v in zip(ev, vec.T):
                if not np.isfinite(lam) or abs(lam) > self.max_eigenvalue_magnitude:
                    continue
                # Deduplicate eigenvalues found by overlapping shifts
                if any(abs(lam - existing) < 1e-5 * max(1.0, abs(lam)) for existing in all_evals):
                    continue
                all_evals.append(complex(lam))
                all_evecs.append(np.asarray(v))
        if not all_evals:
            return np.array([], dtype=np.complex128), np.zeros((N, 0), dtype=np.complex128)
        return np.asarray(all_evals), np.column_stack(all_evecs)

    def solve(self, A: Matrix, M: Matrix | None = None, k: int | None = None) -> tuple[Array, Array]:
        """
        Solve the eigenproblem ``A x = lambda M x`` (or ``A x = lambda x`` if ``M is None``).

        When ``k is None`` or ``k >= N - 1``, uses a direct dense solver for all
        eigenvalues. Otherwise uses ARPACK according to ``self.method``
        (``"shift_invert"``, ``"cayley"``, or ``"multi_shift"``).

        Parameters
        ----------
        A
            The system matrix.
        M
            The mass matrix (optional).
        k
            Number of eigenvalues to compute (optional).

        Returns
        -------
        tuple[Array, Array]
            A tuple containing ``(eigenvalues, eigenvectors)`` sorted by
            descending real part, with eigenvectors stored row-wise.
        """
        N = A.shape[0]
        if k is None or k >= N - 1:
            A_dense = A.toarray() if isinstance(A, sp.spmatrix) else np.asarray(A)
            M_dense = M.toarray() if isinstance(M, sp.spmatrix) else np.asarray(M) if M is not None else None

            A_dense = A_dense.astype(np.float64) if A_dense.dtype == object else A_dense
            if M_dense is not None:
                M_dense = M_dense.astype(np.float64) if M_dense.dtype == object else M_dense

            eigenvalues, eigenvectors = scipy.linalg.eig(A_dense, M_dense)
        elif self.method == "cayley":
            eigenvalues, eigenvectors = self._solve_cayley(A, M, k)
        elif self.method == "multi_shift":
            eigenvalues, eigenvectors = self._solve_multi_shift(A, M, k)
        else:
            v0 = self._starting_vector(N)
            eigenvalues, eigenvectors = spla.eigs(A, k=k, M=M, sigma=self.shift, which="LM", tol=self.tol, v0=v0)

        # Filter infinite / spurious DAE eigenvalues and sort by descending real part
        finite_mask = np.isfinite(eigenvalues) & (np.abs(eigenvalues) < self.max_eigenvalue_magnitude)
        eigenvalues = np.asarray(eigenvalues[finite_mask])
        eigenvectors = np.asarray(eigenvectors[:, finite_mask])
        idx = np.argsort(eigenvalues.real)[::-1]
        if k is not None and len(idx) > k:
            idx = idx[:k]
        # store and return
        self.latest_eigenvalues = np.asarray(eigenvalues[idx])
        self.latest_eigenvectors = np.asarray(eigenvectors.T[idx])
        return (self.latest_eigenvalues, self.latest_eigenvectors)


class BorderedLinearSolver:
    """
    Abstract base class for solving (N + 1) x (N + 1) bordered linear systems.

    Solves systems of the form::

        [ J   b ] [ x ]   [ f ]
        [ c^T d ] [ y ] = [ g ]

    Used in pseudo-arclength continuation, phase/integral constraints, and
    minimally augmented bifurcation tracking.
    """

    def solve(
        self,
        J: Matrix,
        b: Array,
        c: Array,
        d: float,
        f: Array,
        g: float,
    ) -> tuple[Array, float]:
        """
        Solve the bordered linear system.

        Parameters
        ----------
        J
            The ``(N, N)`` core Jacobian matrix (sparse or dense).
        b
            Right border column vector of length ``N``.
        c
            Bottom border row vector of length ``N``.
        d
            Bottom-right scalar entry.
        f
            Top right-hand side vector of length ``N``.
        g
            Bottom right-hand side scalar.

        Returns
        -------
        tuple[Array, float]
            The solution pair ``(x, y)``.
        """
        raise NotImplementedError("'BorderedLinearSolver' is an abstract base class.")


class DirectBorderedLinearSolver(BorderedLinearSolver):
    """
    Bordered linear solver that assembles and directly solves the (N + 1) x (N + 1) matrix.

    Reliable even when ``J`` itself is singular (e.g., exactly at a fold point)
    as long as the full bordered matrix is nonsingular.
    """

    def __init__(self, use_sparse: bool = True) -> None:
        """
        Initialize the DirectBorderedLinearSolver.

        Parameters
        ----------
        use_sparse
            Whether to solve sparse ``J`` using sparse LU (``spsolve``).
        """
        self.use_sparse = use_sparse

    @profile
    def solve(
        self,
        J: Matrix,
        b: Array,
        c: Array,
        d: float,
        f: Array,
        g: float,
    ) -> tuple[Array, float]:
        """Assemble the bordered matrix and solve directly."""
        N = f.size
        rhs = np.append(f, g)
        if self.use_sparse and sp.issparse(J):
            top = sp.hstack((J, b.reshape((N, 1))), format="csr")
            bot = sp.csr_matrix(np.append(c, d).reshape((1, N + 1)))
            A = sp.vstack((top, bot), format="csr")
            sol = np.asarray(spla.spsolve(A, rhs))
        else:
            J_dense = J.toarray() if isinstance(J, sp.spmatrix) else np.asarray(J, dtype=np.float64)
            A_dense = np.empty((N + 1, N + 1), dtype=np.result_type(J_dense, b, c, f, np.float64))
            A_dense[:N, :N] = J_dense
            A_dense[:N, N] = b
            A_dense[N, :N] = c
            A_dense[N, N] = d
            sol = np.asarray(np.linalg.solve(A_dense, rhs))
        return (cast(Array, sol[:N]), float(np.real_if_close(sol[N])))


class KellerBorderedLinearSolver(BorderedLinearSolver):
    """
    Keller's bordering (block-elimination) algorithm with automatic fallback.

    Factorizes the unmodified ``N x N`` core matrix ``J`` once (preserving
    sparsity structure without fill-in from the dense border), solves
    ``J v = b`` and ``J w = f``, and computes the Schur complement
    ``y = (g - c^T w) / (d - c^T v)``, ``x = w - y * v``.

    If ``J`` is singular or severely ill-conditioned (e.g., right at a fold
    point), automatically falls back to :class:`DirectBorderedLinearSolver`
    so the nonsingular bordered system is still solved accurately.
    """

    def __init__(self, residual_tol: float = 1e-8) -> None:
        """
        Initialize the KellerBorderedLinearSolver.

        Parameters
        ----------
        residual_tol
            Relative residual threshold above which the solver falls back to
            a direct bordered solve.
        """
        self.residual_tol = residual_tol
        self._fallback = DirectBorderedLinearSolver(use_sparse=True)

    @profile
    def solve(
        self,
        J: Matrix,
        b: Array,
        c: Array,
        d: float,
        f: Array,
        g: float,
    ) -> tuple[Array, float]:
        """Solve via Keller block elimination with direct fallback near singular J."""
        try:
            if sp.issparse(J):
                lu = spla.splu(sp.csc_matrix(J))
                v = np.asarray(lu.solve(b))
                w = np.asarray(lu.solve(f))
            else:
                J_dense = np.asarray(J, dtype=np.float64)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", scipy.linalg.LinAlgWarning)
                    lu_piv = scipy.linalg.lu_factor(J_dense)
                if np.any(np.abs(np.diag(lu_piv[0])) < 1e-14):
                    return self._fallback.solve(J, b, c, d, f, g)
                v = np.asarray(scipy.linalg.lu_solve(lu_piv, b))
                w = np.asarray(scipy.linalg.lu_solve(lu_piv, f))
            if not (np.all(np.isfinite(v)) and np.all(np.isfinite(w))):
                return self._fallback.solve(J, b, c, d, f, g)

            schur = float(d - np.dot(c, v))
            if not np.isfinite(schur) or abs(schur) < 1e-14:
                return self._fallback.solve(J, b, c, d, f, g)

            y = float((g - np.dot(c, w)) / schur)
            x = cast(Array, w - y * v)

            if not (np.all(np.isfinite(x)) and np.isfinite(y)):
                return self._fallback.solve(J, b, c, d, f, g)

            # Verify residual; near a fold point J can be nearly singular so fall back if inaccurate
            res_top = f - (J.dot(x) + b * y)
            res_bot = g - (float(np.dot(c, x)) + d * y)
            res_norm = max(float(np.max(np.abs(res_top))) if res_top.size > 0 else 0.0, abs(res_bot))
            rhs_scale = max(float(np.max(np.abs(f))) if f.size > 0 else 0.0, abs(g), 1.0)
            if res_norm > self.residual_tol * rhs_scale:
                return self._fallback.solve(J, b, c, d, f, g)

            return (x, y)
        except (RuntimeError, np.linalg.LinAlgError):
            return self._fallback.solve(J, b, c, d, f, g)
