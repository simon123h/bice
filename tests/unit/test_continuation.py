"""Sociable unit tests for continuation and constraints."""

from typing import Any, cast

import numpy as np
import pytest

from bice.continuation.constraints import VolumeConstraint
from bice.continuation.continuation_steppers import NaturalContinuation
from bice.core.equation import Equation
from bice.core.problem import Problem
from bice.core.types import Array


class ParameterizedEquation(Equation):
    """du/dt = -u + p"""

    def __init__(self) -> None:
        super().__init__(shape=(1,))
        self.p = 0.0

    def rhs(self, u: Array) -> Array:
        return -u + self.p


def test_natural_continuation() -> None:
    prob = Problem()
    eq = ParameterizedEquation()
    prob.add_equation(eq)
    prob.u = np.array([0.0])
    prob.continuation_parameter = (eq, "p")

    stepper = NaturalContinuation(ds=0.1)
    prob.continuation_stepper = cast(Any, stepper)

    # First point: p=0, u=0
    prob.newton_solve()
    assert eq.p == 0.0
    np.testing.assert_allclose(prob.u, [0.0])

    # Perform continuation step
    prob.continuation_step()

    # Should have p=0.1, and after Newton solve u=0.1
    assert eq.p == pytest.approx(0.1)
    np.testing.assert_allclose(prob.u, [0.1], atol=1e-5)


def test_volume_constraint() -> None:
    """Test VolumeConstraint which enforces integral of u = constant."""
    prob = Problem()
    # Simple equation where we want to enforce integral
    # Normally used with PDEs, but let's test with a 2D system
    # eq1: du1/dt = -u1 + source
    # eq2: du2/dt = -u2 + source
    # constraint: u1 + u2 = fixed_volume

    class MultiVarEq(Equation):
        def __init__(self) -> None:
            super().__init__(shape=(2,))
            self.source = 0.0  # This will be the Lagrange multiplier from constraint

        def rhs(self, u: Array) -> Array:
            # source acts on both variables
            return -u + self.source

    eq = MultiVarEq()
    prob.add_equation(eq)

    # Volume constraint on eq
    # It adds one degree of freedom (the source/Lagrange multiplier)
    vc = VolumeConstraint(eq)
    vc.fixed_volume = 10.0
    prob.add_equation(vc)

    # Total DOFs: 2 (from eq) + 1 (from vc) = 3
    assert prob.ndofs == 3

    # Initial guess
    prob.u = np.array([5.0, 5.0, 0.0])

    # Solve
    prob.newton_solve()

    # At steady state: -u1 + source = 0, -u2 + source = 0 => u1 = u2 = source
    # Volume constraint (parametric with fixed_volume=10):
    # trapezoid(u, x) = 10. Since x=[0, 1], trapz is essentially the sum/mean for these discrete points.
    # For N=2 points at x=0, 1, trapz(u, [0, 1]) = 0.5 * (u1 + u2) * (1-0) = 0.5 * (u1 + u2)
    # 0.5 * (u1 + u2) = 10 => u1 + u2 = 20 => 2 * source = 20 => source = 10
    # So u1=10, u2=10, source=10
    np.testing.assert_allclose(prob.u, [10.0, 10.0, 10.0], atol=1e-5)


def test_pseudo_arclength_continuation_through_fold() -> None:
    """Verify PseudoArclengthContinuation smoothly passes through a fold where J is singular."""

    class FoldEquation(Equation):
        """0 = p - u^2: fold at (u=0, p=0) where J = -2u = 0 is singular."""

        def __init__(self) -> None:
            super().__init__(shape=(1,))
            self.p = 1.0

        def rhs(self, u: Array) -> Array:
            return self.p - u**2

        def jacobian(self, u: Array) -> Array:
            return np.asarray([[-2.0 * u[0]]])

    class FoldProblem(Problem):
        def __init__(self) -> None:
            super().__init__()
            self.fold_eq = FoldEquation()
            self.add_equation(self.fold_eq)
            self.u = np.array([1.0])
            self.continuation_parameter = (self.fold_eq, "p")
            self.settings.neigs = 0
            self.drhs_dp_calls = 0

        def drhs_dp(self, u: Array) -> Array:
            self.drhs_dp_calls += 1
            return np.ones_like(u)

    prob = FoldProblem()
    prob.continuation_stepper.ds = -0.1
    prob.continuation_stepper.parameter_arc_length_proportion = 0.5

    u_vals = [float(prob.u[0])]
    p_vals = [prob.get_continuation_parameter()]
    for _ in range(35):
        prob.continuation_step()
        u_vals.append(float(prob.u[0]))
        p_vals.append(prob.get_continuation_parameter())
        # Every converged point must satisfy p - u^2 = 0 to machine/tol precision
        assert abs(p_vals[-1] - u_vals[-1] ** 2) < 1e-7

    # Must have used analytical drhs_dp hook
    assert prob.drhs_dp_calls > 0
    # Must have crossed the fold u = 0 into the lower branch u < 0
    assert min(u_vals) < -0.5
    assert min(p_vals) == pytest.approx(0.0, abs=0.05)
