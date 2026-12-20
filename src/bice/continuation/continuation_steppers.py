"""Parameter continuation stepping strategies."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np
import scipy.sparse as sp

from bice.core.profiling import profile
from bice.core.solvers import BorderedLinearSolver, KellerBorderedLinearSolver
from bice.core.types import Array, Matrix

if TYPE_CHECKING:
    from bice.core.continuation_problem import ContinuationProblemProtocol
    from bice.core.problem import Problem

    type ProblemLike = Problem | ContinuationProblemProtocol


class ContinuationStepper:
    """
    Abstract base class for all parameter continuation-steppers.

    Specifies attributes and methods that all continuation-steppers should have.
    """

    def __init__(self, ds: float = 1e-3) -> None:
        """
        Initialize the ContinuationStepper.

        Parameters
        ----------
        ds
            The initial continuation step size.
        """
        #: continuation step size
        self.ds = ds

    def step(self, problem: ProblemLike) -> None:
        """
        Perform a continuation step on a problem.

        Parameters
        ----------
        problem
            The problem to step.

        Raises
        ------
        NotImplementedError
            This is an abstract base class.
        """
        raise NotImplementedError("'ContinuationStepper' is an abstract base class - do not use for actual parameter continuation!")

    def factory_reset(self) -> None:
        """
        Reset the continuation-stepper parameters & storage to default.

        Useful when starting off a new solution point, switching branches or
        switching the principal continuation parameter.
        """


class NaturalContinuation(ContinuationStepper):
    """
    Natural parameter continuation stepper.

    The simplest continuation method, where the parameter is incremented
    by a fixed step size, and the new solution is found using Newton's method.
    """

    def step(self, problem: ProblemLike) -> None:
        """
        Perform a natural continuation step on a problem.

        Updates the parameter by `ds` and solves with Newton's method.

        Parameters
        ----------
        problem
            The problem to step.
        """
        # update the parameter value
        p = problem.get_continuation_parameter()
        problem.set_continuation_parameter(p + self.ds)
        # solve the problem with a Newton solver
        problem.newton_solve()


class PseudoArclengthContinuation(ContinuationStepper):
    """
    Pseudo-arclength parameter continuation stepper.

    A robust continuation method that can follow solution branches through
    limit points (folds) by adding an arclength constraint to the system.
    Uses a configurable :class:`BorderedLinearSolver` (defaulting to Keller's
    bordering algorithm with automatic direct fallback near folds).
    """

    def __init__(self, ds: float = 1e-3) -> None:
        """
        Initialize the PseudoArclengthContinuation.

        Parameters
        ----------
        ds
            The initial step size.
        """
        super().__init__(ds)
        #: convergence tolerance for both residual and Newton step norms
        self.convergence_tolerance = 1e-8
        #: maximum number of newton iterations for solving
        self.max_newton_iterations = 30
        #: should the step size be adapted while stepping?
        self.adapt_stepsize = True
        #: the desired number of newton iterations for solving,
        #: step size is adapted if we over/undershoot this number
        self.ndesired_newton_steps = 3
        #: the actual number of newton iterations taken in the last continuation step
        self.nnewton_iter_taken: int | None = None
        #: ds decreases by this factor when more than desired_newton_steps are performed
        self.ds_decrease_factor = 0.5
        #: ds increases by this factor when fewer than desired_newton_steps are performed
        self.ds_increase_factor = 1.1
        #: maximum step size
        self.ds_max = 1e0
        #: minimum step size
        self.ds_min = 1e-9
        #: Rescale the parameter constraint, for numerical stability.
        #: May be decreased, e.g. for very sharp folds.
        self.parameter_arc_length_proportion: float = 1.0
        #: base finite-difference step for central parameter derivatives d(rhs)/dp
        #: (near-optimal O(eps_mach^(1/3)) for float64 central differences)
        self.fd_epsilon = 1e-6
        #: bordered linear solver for the (N + 1) x (N + 1) augmented Newton system
        self.bordered_solver: BorderedLinearSolver = KellerBorderedLinearSolver()
        #: most recent unit tangent vector [t_u, t_p] along the branch
        self.latest_tangent: Array | None = None

    def factory_reset(self) -> None:
        """Reset cached tangent when starting a new branch."""
        self.latest_tangent = None

    def _compute_drhs_dp(self, problem: ProblemLike, u: Array, p: float) -> Array:
        """
        Compute the parameter derivative d(rhs)/dp at ``(u, p)``.

        Uses ``problem.drhs_dp(u)`` if implemented by the problem (e.g., via
        analytical formula or AD); otherwise falls back to scaled central
        finite differences.
        """
        problem.set_continuation_parameter(p)
        drhs_dp_fn = getattr(problem, "drhs_dp", None)
        if callable(drhs_dp_fn):
            res = drhs_dp_fn(u)
            if res is not None:
                return np.asarray(res, dtype=np.float64).ravel()

        eps = self.fd_epsilon * max(1.0, abs(p))
        problem.set_continuation_parameter(p - eps)
        rhs_1 = problem.rhs(u)
        problem.set_continuation_parameter(p + eps)
        rhs_2 = problem.rhs(u)
        problem.set_continuation_parameter(p)
        return cast(Array, (rhs_2 - rhs_1) / (2.0 * eps))

    @profile
    def step(self, problem: ProblemLike) -> None:
        """
        Perform a pseudo-arclength continuation step on a problem.

        Calculates the tangent predictor and corrects with a bordered
        Newton-Raphson iteration on the extended system.

        Parameters
        ----------
        problem
            The problem to step.

        Raises
        ------
        np.linalg.LinAlgError
            If the Newton solver fails to converge even after step size reduction.
        """
        p = problem.get_continuation_parameter()
        u = problem.u.copy()
        N = u.size
        # save the old variables
        u_old, p_old = u.copy(), p
        theta = float(self.parameter_arc_length_proportion)

        # check if we know at least the two previous continuation points
        if problem.history.length > 1 and problem.history.type == "continuation":
            # secant tangent in phase-space from the previous continuation point
            tangent = np.append(
                u - problem.history.u(-1),
                p - problem.history.continuation_parameter(-1),
            )
            norm_t = float(np.linalg.norm(tangent))
            if norm_t == 0.0:
                raise np.linalg.LinAlgError("Zero tangent vector encountered during continuation.")
            tangent = tangent / (norm_t * np.sign(problem.history.step_size(-1)))
        else:
            # calculate initial tangent from bordered system:
            # [ J    drhs_dp ] [ t_u ] = [ 0 ]
            # [ 0^T  1       ] [ t_p ]   [ 1 ]
            jac = problem.jacobian(u)
            drhs_dp = self._compute_drhs_dp(problem, u, p)
            t_u, t_p = self.bordered_solver.solve(
                jac,
                drhs_dp,
                np.zeros(N, dtype=np.float64),
                1.0,
                np.zeros(N, dtype=np.float64),
                1.0,
            )
            tangent = np.append(t_u, t_p)
            tangent = tangent / np.linalg.norm(tangent)
            # make sure that the tangent points in positive parameter direction
            if tangent[-1] != 0.0:
                tangent = tangent * np.sign(tangent[-1])

        t_u_vec = tangent[:N]
        t_p_val = float(tangent[N])

        # make initial predictor guess: (u, p) -> (u, p) + ds * tangent
        u = u + self.ds * t_u_vec
        p = p + self.ds * t_p_val

        converged = False
        count = 0
        while not converged and count < self.max_newton_iterations:
            problem.set_continuation_parameter(p)
            jac = problem.jacobian(u)
            drhs_dp = self._compute_drhs_dp(problem, u, p)
            rhs_u = problem.rhs(u)
            arclength_condition = float((u - u_old).dot(t_u_vec) + (p - p_old) * t_p_val * theta - self.ds)

            # Solve bordered Newton step:
            # [ J         drhs_dp     ] [ du ] = [ rhs_u               ]
            # [ t_u^T     theta * t_p ] [ dp ]   [ arclength_condition ]
            du, dp = self.bordered_solver.solve(
                jac,
                drhs_dp,
                t_u_vec,
                theta * t_p_val,
                rhs_u,
                arclength_condition,
            )
            u = u - du
            p = p - dp
            count += 1

            # Check BOTH step norm and updated residual norm
            step_norm = float(np.sqrt(np.dot(du, du) + dp * dp))
            if step_norm < self.convergence_tolerance:
                problem.set_continuation_parameter(p)
                rhs_new = problem.rhs(u)
                arc_new = float((u - u_old).dot(t_u_vec) + (p - p_old) * t_p_val * theta - self.ds)
                res_norm = max(float(np.max(np.abs(rhs_new))) if rhs_new.size > 0 else 0.0, abs(arc_new))
                converged = res_norm < self.convergence_tolerance

        # update number of steps taken
        self.nnewton_iter_taken = count

        if converged:
            problem.u = u
            problem.set_continuation_parameter(p)
            # Store unit secant tangent of this accepted step (signed in continuation direction)
            step_vec = np.append(u - u_old, p - p_old)
            step_norm_total = float(np.linalg.norm(step_vec))
            if step_norm_total > 0.0:
                self.latest_tangent = step_vec / (step_norm_total * np.sign(self.ds))
            else:
                self.latest_tangent = tangent.copy()
        else:
            # reset to old values
            problem.u = u_old
            problem.set_continuation_parameter(p_old)
            if abs(self.ds) < self.ds_min:
                raise np.linalg.LinAlgError(f"Newton solver did not converge after {count} iterations!")
            self.ds /= 2
            print(f"Newton solver did not converge, trying again with ds = {self.ds:.3e}")
            self.step(problem)
            return

        # adapt step size
        if self.adapt_stepsize:
            if count > self.ndesired_newton_steps and abs(self.ds) > self.ds_min:
                self.ds = max(abs(self.ds) * self.ds_decrease_factor, self.ds_min) * np.sign(self.ds)
            elif count < self.ndesired_newton_steps:
                self.ds = min(abs(self.ds) * self.ds_increase_factor, self.ds_max) * np.sign(self.ds)

    def _linear_solve(self, A: Matrix, b: Array, use_sparse_matrices: bool = False) -> Array:
        """
        Solve the linear system A*x = b for x and return x.

        Parameters
        ----------
        A
            The system matrix.
        b
            The right-hand side vector.
        use_sparse_matrices
            Whether to enforce sparse matrix solving.

        Returns
        -------
        Array
            The solution vector.
        """
        if use_sparse_matrices and not sp.issparse(A):
            A = sp.csr_matrix(A)
        if sp.issparse(A):
            return cast(Array, sp.linalg.spsolve(sp.csr_matrix(A), b))
        return cast(Array, np.linalg.solve(A, b))
