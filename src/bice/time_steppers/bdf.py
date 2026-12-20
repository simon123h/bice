"""Backward Differentiation Formula (BDF) time-stepping schemes."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np
import scipy.integrate
import scipy.sparse as sp
from scipy.integrate import BDF as ScipyBDF

from bice.core.types import Array, Matrix

from .time_steppers import TimeStepper, is_identity_mass_matrix, solve_mass_matrix

if TYPE_CHECKING:
    from bice.core.problem import Problem


class BDF2(TimeStepper):
    """
    Second-order Backward Differentiation Formula (BDF2) scheme.

    An implicit method for solving stiff ODEs and DAEs ``M du/dt = rhs(u)``,
    including systems with singular mass matrices (e.g., algebraic constraints).
    Uses a first-order implicit Euler startup step when history is unavailable.
    """

    def __init__(self, dt: float = 1e-3) -> None:
        """
        Initialize the BDF2 time-stepper.

        Parameters
        ----------
        dt
            The time step size.
        """
        super().__init__(dt)
        #: the order of the scheme
        self.order = 2

    def step(self, problem: Problem) -> None:
        """
        Perform a single BDF2 step.

        Uses the problem's history to retrieve previous solutions for the
        multi-step formula ``M (3 u_{n+1} - 4 u_n + u_{n-1}) = 2 dt rhs(u_{n+1})``.
        Falls back to an implicit Euler step on startup when no previous
        solution exists in ``problem.history``.

        Parameters
        ----------
        problem
            The problem instance to step in time.
        """
        # advance in time
        problem.time += self.dt
        M = problem.mass_matrix()
        u_1 = problem.u.copy()

        if problem.history.length > 1:
            u_2 = problem.history.u(1)

            def f(u: Array) -> Array:
                return cast(Array, 2.0 * self.dt * problem.rhs(u) - M.dot(3.0 * u - 4.0 * u_1 + u_2))

            def J(u: Array) -> Matrix:
                return cast(Matrix, 2.0 * self.dt * problem.jacobian(u) - 3.0 * M)

        else:
            # Implicit Euler startup step: M (u - u_1) = dt * rhs(u)
            def f(u: Array) -> Array:
                return cast(Array, self.dt * problem.rhs(u) - M.dot(u - u_1))

            def J(u: Array) -> Matrix:
                return cast(Matrix, self.dt * problem.jacobian(u) - M)

        problem.u = problem.newton_solver.solve(f, u_1, J)


class BDF(TimeStepper):
    """
    Variable-order Backward Differentiation Formula (BDF) scheme.

    A wrapper around ``scipy.integrate.BDF`` for adaptive time-stepping
    with variable order. Supports invertible mass matrices ``M`` via
    ``du/dt = M^{-1} rhs(u)``, and raises a ``ValueError`` if ``M`` is
    singular (DAE).
    """

    def __init__(self, problem: Problem, dt_max: float = np.inf) -> None:
        """
        Initialize the adaptive BDF time-stepper.

        Parameters
        ----------
        problem
            The problem instance to solve.
        dt_max
            Maximum allowed time step size.
        """
        super().__init__()
        #: reference to the problem
        self.problem = problem
        #: relative tolerance for the solver
        self.rtol = 1e-5
        #: absolute tolerance for the solver
        self.atol = 1e-8
        #: maximum allowed time step size
        self.dt_max = dt_max
        # internal storage for the scipy BDF solver instance
        self.bdf: ScipyBDF | None = None
        self.factory_reset()

    def step(self, problem: Problem) -> None:
        """
        Perform a single adaptive BDF step.

        Parameters
        ----------
        problem
            The problem instance to step in time.
        """
        assert self.bdf is not None
        self.bdf.step()
        self.dt = float(self.bdf.step_size)
        self.problem.time = float(self.bdf.t)
        self.problem.u = self.bdf.y

    def factory_reset(self) -> None:
        """
        Reset the underlying scipy BDF solver instance.

        Useful when the problem state changes significantly. Validates that the
        problem's mass matrix is invertible (not a singular DAE).
        """
        M = self.problem.mass_matrix()
        n = self.problem.ndofs
        name = type(self).__name__
        use_mass_inv = not is_identity_mass_matrix(M, n)
        if use_mass_inv:
            # Validate invertibility eagerly
            solve_mass_matrix(M, np.zeros(n, dtype=np.float64), name)

        def f(t: float, u: Array) -> Array:
            self.problem.time = t
            rhs_val = cast(Array, self.problem.rhs(u))
            if not use_mass_inv:
                return rhs_val
            return solve_mass_matrix(M, rhs_val, name)

        def jac(t: float, u: Array) -> Matrix:
            self.problem.time = t
            J = self.problem.jacobian(u)
            if not use_mass_inv:
                return J
            M_dense = M.toarray() if isinstance(M, sp.spmatrix) else np.asarray(M, dtype=np.float64)
            J_dense = J.toarray() if isinstance(J, sp.spmatrix) else np.asarray(J, dtype=np.float64)
            return np.linalg.solve(M_dense, J_dense)

        self.bdf = scipy.integrate.BDF(
            f,
            self.problem.time,
            self.problem.u,
            self.problem.time + 1e18,
            jac=jac,
            max_step=self.dt_max,
            rtol=self.rtol,
            atol=self.atol,
            vectorized=False,
        )
