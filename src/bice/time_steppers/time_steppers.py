"""Base classes for time-stepping algorithms."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from bice.core.types import Array, Matrix

if TYPE_CHECKING:
    from bice.core.problem import Problem


def is_identity_mass_matrix(M: Matrix, n: int) -> bool:
    """
    Check whether mass matrix ``M`` is the ``n x n`` identity matrix.

    Parameters
    ----------
    M
        The mass matrix.
    n
        Expected matrix dimension.

    Returns
    -------
    bool
        True if ``M`` equals the identity matrix.
    """
    if sp.issparse(M):
        M_csr = sp.csr_matrix(M)
        if M_csr.shape != (n, n):
            return False
        diff = M_csr - sp.eye(n, format="csr")
        diff.eliminate_zeros()
        return bool(diff.nnz == 0)
    M_arr = np.asarray(M)
    return M_arr.shape == (n, n) and bool(np.array_equal(M_arr, np.eye(n)))


def solve_mass_matrix(M: Matrix, rhs: Array, stepper_name: str) -> Array:
    """
    Solve ``M * x = rhs`` for explicit/ODE time steppers.

    Uses a zero-overhead fast path when ``M`` is the identity matrix and raises
    a clear ``ValueError`` when ``M`` is singular (i.e., a DAE with algebraic
    constraints).

    Parameters
    ----------
    M
        The problem's mass matrix.
    rhs
        Right-hand side vector ``F(u)``.
    stepper_name
        Name of the calling time-stepper (for error messages).

    Returns
    -------
    Array
        The time derivative ``du/dt = M^{-1} F(u)``.

    Raises
    ------
    ValueError
        If ``M`` is singular (DAE) and cannot be inverted by this stepper.
    """
    n = rhs.size
    if is_identity_mass_matrix(M, n):
        return rhs

    if sp.issparse(M):
        M_csc = sp.csc_matrix(M)
        # Fast check for zero rows (e.g., algebraic constraints with M = 0)
        M_csr = sp.csr_matrix(M_csc)
        row_nnz = np.diff(M_csr.indptr)
        if np.any(row_nnz == 0):
            raise ValueError(
                f"{stepper_name} does not support singular mass matrices (DAEs / algebraic constraints). "
                "Use an implicit DAE-capable time stepper such as ImplicitEuler or BDF2."
            )
        try:
            lu = spla.splu(M_csc)
            return cast(Array, np.asarray(lu.solve(rhs)))
        except RuntimeError as err:
            raise ValueError(
                f"{stepper_name} encountered a singular mass matrix (DAE). "
                "Use an implicit DAE-capable time stepper such as ImplicitEuler or BDF2."
            ) from err

    M_arr = np.asarray(M, dtype=np.float64)
    if np.any(np.all(M_arr == 0.0, axis=1)):
        raise ValueError(
            f"{stepper_name} does not support singular mass matrices (DAEs / algebraic constraints). "
            "Use an implicit DAE-capable time stepper such as ImplicitEuler or BDF2."
        )
    try:
        cond = np.linalg.cond(M_arr)
        if not np.isfinite(cond) or cond > 1e15:
            raise np.linalg.LinAlgError("Singular or nearly singular mass matrix.")
        return cast(Array, np.linalg.solve(M_arr, rhs))
    except np.linalg.LinAlgError as err:
        raise ValueError(
            f"{stepper_name} encountered a singular mass matrix (DAE). "
            "Use an implicit DAE-capable time stepper such as ImplicitEuler or BDF2."
        ) from err


class TimeStepper:
    """
    Abstract base class for all time-steppers.

    Specifies attributes and methods that all time-steppers should have.
    """

    def __init__(self, dt: float = 1e-2) -> None:
        """
        Initialize the time-stepper.

        Parameters
        ----------
        dt
            The time step size.
        """
        #: the time step size
        self.dt = dt

    def step(self, problem: Problem) -> None:
        """
        Perform a single time step on a problem.

        Parameters
        ----------
        problem
            The problem instance to step in time.

        Raises
        ------
        NotImplementedError
            This is an abstract base class.
        """
        raise NotImplementedError("'TimeStepper' is an abstract base class - do not use for actual time-stepping!")


class Euler(TimeStepper):
    """
    Explicit Euler (Forward Euler) scheme.

    A first-order numerical procedure for solving ordinary differential equations
    ``M du/dt = rhs(u)`` with an invertible mass matrix ``M``.
    """

    def step(self, problem: Problem) -> None:
        """
        Perform a single explicit Euler step.

        Parameters
        ----------
        problem
            The problem instance to step in time.
        """
        M = problem.mass_matrix()
        dudt = solve_mass_matrix(M, problem.rhs(problem.u), type(self).__name__)
        problem.u = problem.u + self.dt * dudt
        problem.time += self.dt


class ImplicitEuler(TimeStepper):
    """
    Implicit Euler (Backward Euler) scheme.

    A first-order implicit method for solving ordinary differential and
    differential-algebraic equations ``M du/dt = rhs(u)``, offering strong
    stability for stiff systems and supporting singular mass matrices.
    """

    def step(self, problem: Problem) -> None:
        """
        Perform a single implicit Euler step.

        Uses the problem's Newton solver to find the solution at the next time level.

        Parameters
        ----------
        problem
            The problem instance to step in time.
        """
        # advance in time
        problem.time += self.dt
        # obtain the mass matrix
        M = problem.mass_matrix()
        u_old = problem.u.copy()

        def f(u: Array) -> Array:
            # assemble the system
            return cast(Array, problem.rhs(u) - M.dot(u - u_old) / self.dt)

        def J(u: Array) -> Matrix:
            # Jacobian of the system
            return cast(Matrix, problem.jacobian(u) - M / self.dt)

        # solve it with a Newton solver
        problem.u = problem.newton_solver.solve(f, u_old, J)
