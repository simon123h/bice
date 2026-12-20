"""Deflation operator for detecting disconnected branches."""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import numpy as np
import scipy.sparse as sp

from bice.core.types import Array, Matrix


class DeflationOperator:
    """
    A deflation operator M for deflated continuation.

    Adds singularities to the equation at given solutions u_i:
    0 = F(u) --> 0 = M(u) * F(u)
    with
    M(u) = product_i <u_i - u, u_i - u>^-p + shift

    The parameters are:
      p: some exponent to the norm <u, v>
      shift: some constant added shift parameter for numerical stability
    """

    def __init__(self) -> None:
        """Initialize the DeflationOperator."""
        #: the order of the norm that will be used for the deflation operator
        self.p: float = 2.0
        #: small constant in the deflation operator, for numerical stability
        self.shift: float = 0.5
        #: list of solutions, that will be suppressed by the deflation operator
        self.solutions: list[Array] = []

    def _product_term(self, u: Array) -> float:
        """
        Compute the unshifted deflation product term.

        Parameters
        ----------
        u
            The vector of unknowns.

        Returns
        -------
        float
            The value of product_i <u_i - u, u_i - u>^-p.
        """
        if not self.solutions:
            return 1.0
        return float(np.prod([np.dot(u_i - u, u_i - u) ** (-self.p) for u_i in self.solutions]))

    def operator(self, u: Array) -> float:
        """
        Obtain the value of the deflation operator for given u.

        Parameters
        ----------
        u
            The vector of unknowns.

        Returns
        -------
        float
            The value of the operator.
        """
        return self._product_term(u) + self.shift

    def D_operator(self, u: Array) -> Array:
        """
        Calculate the gradient of the deflation operator for given u.

        Parameters
        ----------
        u
            The vector of unknowns.

        Returns
        -------
        Array
            The gradient vector dM(u)/du.
        """
        if not self.solutions:
            return np.zeros_like(u, dtype=np.float64)
        prod = self._product_term(u)
        return cast(Array, 2.0 * self.p * prod * np.sum([(uk - u) / np.dot(uk - u, uk - u) for uk in self.solutions], axis=0))

    def deflated_rhs(self, rhs: Callable[[Array], Array]) -> Callable[[Array], Array]:
        """
        Deflate the rhs of some equation.

        Returns a new function that represents M(u) * rhs(u).

        Parameters
        ----------
        rhs
            The original right-hand side function.

        Returns
        -------
        callable
            The deflated rhs function.
        """

        def new_rhs(u: Array) -> Array:
            # multiply rhs with deflation operator
            return self.operator(u) * rhs(u)

        # return the function object
        return new_rhs

    def deflated_jacobian(self, rhs: Callable[[Array], Array], jacobian: Callable[[Array], Matrix]) -> Callable[[Array], Matrix]:
        """
        Generate the exact Jacobian of the deflated rhs M(u) * F(u).

        By the product rule, d(M(u) F(u))/du = M(u) J(u) + F(u) (dM(u)/du)^T,
        where the second term is a rank-1 outer product. For large sparse
        systems, prefer :meth:`newton_step` or :meth:`solve`, which apply the
        Sherman-Morrison formula without forming the dense rank-1 update.

        Parameters
        ----------
        rhs
            The original right-hand side function.
        jacobian
            The original Jacobian function.

        Returns
        -------
        callable
            The deflated Jacobian function.
        """

        def new_jac(u: Array) -> Matrix:
            op = self.operator(u)
            D_op = self.D_operator(u)
            f = np.asarray(rhs(u))
            J = jacobian(u)
            J_dense = J.toarray() if isinstance(J, sp.spmatrix) else np.asarray(J)
            return np.asarray(op * J_dense + np.outer(f, D_op))

        return new_jac

    def newton_step(
        self,
        u: Array,
        rhs: Callable[[Array], Array],
        jacobian: Callable[[Array], Matrix],
        linear_solver: Callable[[Matrix, Array], Array] | None = None,
    ) -> Array:
        """
        Compute one deflated Newton update du using the Sherman-Morrison formula.

        Solves (M(u) J(u) + F(u) (dM/du)^T) du = M(u) F(u) with a single linear
        solve of the unmodified (sparse) Jacobian J(u) y = F(u), followed by
        the exact scalar rescaling du = y / (1 + <dM/du, y> / M(u)).

        Parameters
        ----------
        u
            The current iterate.
        rhs
            The original right-hand side function F(u).
        jacobian
            The original Jacobian function J(u).
        linear_solver
            Optional custom linear solver ``(A, b) -> x`` solving ``A x = b``.

        Returns
        -------
        Array
            The deflated Newton step ``du`` (so ``u_next = u - du``).

        Raises
        ------
        np.linalg.LinAlgError
            If the Sherman-Morrison denominator vanishes.
        """
        f = np.asarray(rhs(u))
        J = jacobian(u)
        if linear_solver is not None:
            y = np.asarray(linear_solver(J, f))
        elif sp.issparse(J):
            y = np.asarray(sp.linalg.spsolve(sp.csr_matrix(J), f))
        else:
            y = np.asarray(np.linalg.solve(J, f))

        if not self.solutions:
            return y

        op = self.operator(u)
        D_op = self.D_operator(u)
        denom = 1.0 + float(np.dot(D_op, y)) / op
        if abs(denom) < 1e-15:
            raise np.linalg.LinAlgError("Singular Sherman-Morrison update in deflated Newton step.")
        return cast(Array, y / denom)

    def solve(
        self,
        rhs: Callable[[Array], Array],
        u0: Array,
        jacobian: Callable[[Array], Matrix],
        tol: float = 1e-8,
        max_iterations: int = 100,
        linear_solver: Callable[[Matrix, Array], Array] | None = None,
    ) -> Array:
        """
        Solve the deflated system M(u) F(u) = 0 using sparse Sherman-Morrison Newton.

        Parameters
        ----------
        rhs
            The original right-hand side function F(u).
        u0
            Initial guess.
        jacobian
            The original Jacobian function J(u).
        tol
            Convergence tolerance on the max-abs deflated residual.
        max_iterations
            Maximum number of Newton iterations.
        linear_solver
            Optional custom linear solver ``(A, b) -> x``.

        Returns
        -------
        Array
            The converged solution vector.

        Raises
        ------
        np.linalg.LinAlgError
            If Newton iteration does not converge within ``max_iterations``.
        """
        u = np.array(u0, copy=True)
        err = np.inf
        for _ in range(max_iterations):
            du = self.newton_step(u, rhs, jacobian, linear_solver=linear_solver)
            u = u - du
            res = self.operator(u) * np.asarray(rhs(u))
            err = float(np.max(np.abs(res))) if res.size > 0 else 0.0
            if err < tol:
                return u
        raise np.linalg.LinAlgError(f"Deflated Newton solver did not converge! Max. residuals: {err:.2e} after {max_iterations} iterations")

    def add_solution(self, u: Array) -> None:
        """
        Add a solution to the list of solutions used for deflation.

        Parameters
        ----------
        u
            The solution to deflate.
        """
        self.solutions.append(np.asarray(u).copy())

    def remove_solution(self, u: Array) -> None:
        """
        Remove a solution from the list of solutions used for deflation.

        Parameters
        ----------
        u
            The solution to remove.

        Raises
        ------
        ValueError
            If the solution is not present in ``self.solutions``.
        """
        u_arr = np.asarray(u)
        for idx, sol in enumerate(self.solutions):
            if np.array_equal(sol, u_arr):
                self.solutions.pop(idx)
                return
        raise ValueError("Solution not found in DeflationOperator.solutions.")

    def clear_solutions(self) -> None:
        """Clear the list of solutions used for deflation."""
        self.solutions = []
