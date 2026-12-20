"""Solver implementations (Newton, Eigenvalues)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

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
    A wrapper to the powerful iterative Eigensolver ARPACK.

    Finds eigenvalues and eigenvectors of an eigenproblem.
    """

    def __init__(self) -> None:
        """Initialize the EigenSolver."""
        #: The shift used for the shift-invert method in the iterative eigensolver.
        #: If shift != None, the eigensolver will find the eigenvalues near the
        #: value of the shift first
        self.shift = 0.0
        #: results of the latest eigenvalue computation
        self.latest_eigenvalues: Array | None = None
        #: results of the latest eigenvector computation
        self.latest_eigenvectors: Array | None = None
        #: convergence tolerance of the eigensolver
        self.tol = 1e-8

    def solve(self, A: Matrix, M: Matrix | None = None, k: int | None = None) -> tuple[Array, Array]:
        """
        Solve the eigenproblem A*x = v*x for the eigenvalues v and the eigenvectors x.

        If an unsigned integer `k` is given, the iterative eigensolver ARPACK will
        calculate the k first eigenvalues sorted by the largest real part. Otherwise
        a direct eigensolver will be used to calculate all eigenvalues.

        If a mass matrix `M` is given, the generalized eigenvalue A*x = v*M*x will
        be solved.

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
            A tuple containing (eigenvalues, eigenvectors).
        """
        # number of degrees of freedom
        N = A.shape[0]
        if k is None or (k is not None and k >= N - 1):
            # if no number of values was specified, use a direct eigensolver for
            # computing all eigenvalues
            A_dense = A.toarray() if isinstance(A, sp.spmatrix) else np.asarray(A)
            M_dense = M.toarray() if isinstance(M, sp.spmatrix) else np.asarray(M) if M is not None else None

            # Ensure we have proper numeric dtypes, not object arrays
            A_dense = A_dense.astype(np.float64) if A_dense.dtype == object else A_dense
            if M_dense is not None:
                M_dense = M_dense.astype(np.float64) if M_dense.dtype == object else M_dense

            eigenvalues, eigenvectors = scipy.linalg.eig(A_dense, M_dense)
        else:
            # else: compute only the largest k eigenvalues with an iterative eigensolver
            # this iterative eigensolver relies on ARPACK (Arnoldi method)
            # A: matrix of which we compute the eigenvalues
            # k: number of eigenvalues to compute in iterative method
            # M: mass matrix for generized eigenproblem A*x=w*M*x
            # which: order of eigenvalues to compute ('LM' = largest magnitude is
            # default and the fastest)
            # sigma: Find eigenvalues near sigma using shift-invert mode.
            # v0: Starting vector for iteration. Default: random.
            #     This may not be deterministic, since it is random! For this reason,
            #     pde2path uses a [1,...,1]-vector
            # For more info, see the documentation:
            # https://docs.scipy.org/doc/scipy/reference/generated/sp.linalg.eigs.html
            eigenvalues, eigenvectors = sp.linalg.eigs(A, k=k, M=M, sigma=self.shift, which="LM", tol=self.tol)
        # sort by largest eigenvalue (largest real part) and filter infinite eigenvalues
        idx = np.argsort(eigenvalues)[::-1]
        idx = idx[np.isfinite(eigenvalues[idx])]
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
                lu_piv = scipy.linalg.lu_factor(J_dense)
                v = np.asarray(scipy.linalg.lu_solve(lu_piv, b))
                w = np.asarray(scipy.linalg.lu_solve(lu_piv, f))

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
