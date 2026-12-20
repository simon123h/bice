"""Sociable unit tests for time stepper classes."""

import numpy as np
import pytest
import scipy.sparse as sp

from bice.continuation.constraints import VolumeConstraint
from bice.core.equation import Equation
from bice.core.problem import Problem
from bice.core.solvers import MyNewtonSolver
from bice.core.types import Array, Matrix, Shape
from bice.time_steppers.bdf import BDF, BDF2
from bice.time_steppers.runge_kutta import RungeKutta4, RungeKuttaFehlberg45
from bice.time_steppers.time_steppers import Euler, ImplicitEuler


class DecayEquation(Equation):
    """du/dt = -u. Analytical solution: u(t) = u(0) * exp(-t)."""

    def __init__(self, shape: Shape = (1,)) -> None:
        super().__init__(shape=shape)

    def rhs(self, u: Array) -> Array:
        return -u

    def jacobian(self, u: Array) -> Array:
        return np.asarray([[-1.0]])


def test_euler_step() -> None:
    prob = Problem()
    prob.add_equation(DecayEquation())
    prob.u = np.array([1.0])
    dt = 0.1
    prob.time_stepper = Euler(dt=dt)

    prob.time_step()
    # Euler: u_new = u_old + dt * f(u_old) = 1.0 + 0.1 * (-1.0) = 0.9
    np.testing.assert_allclose(prob.u, [0.9])
    assert prob.time == pytest.approx(0.1)


def test_implicit_euler_step() -> None:
    prob = Problem()
    prob.add_equation(DecayEquation())
    prob.u = np.array([1.0])
    dt = 0.1
    prob.time_stepper = ImplicitEuler(dt=dt)

    prob.time_step()
    # Implicit Euler: u_new = u_old + dt * f(u_new)
    # u_new = 1.0 + 0.1 * (-u_new) => u_new (1 + 0.1) = 1.0 => u_new = 1.0 / 1.1 approx 0.90909
    np.testing.assert_allclose(prob.u, [1.0 / 1.1])


def test_rk4_step() -> None:
    prob = Problem()
    prob.add_equation(DecayEquation())
    prob.u = np.array([1.0])
    dt = 0.1
    prob.time_stepper = RungeKutta4(dt=dt)

    prob.time_step()
    # RK4 is much more accurate. Analytical: exp(-0.1) approx 0.904837
    expected = np.exp(-0.1)
    np.testing.assert_allclose(prob.u, [expected], atol=1e-5)


def test_bdf2_step() -> None:
    prob = Problem()
    prob.add_equation(DecayEquation())
    prob.u = np.array([1.0])
    dt = 0.1
    prob.time_stepper = BDF2(dt=dt)

    # BDF2 needs history. First step might fallback to something else or use available history.
    # Implementation check:
    # u_1 = problem.u
    # u_2 = problem.history.u(1) if problem.history.length > 1 else u_1

    prob.time_step()
    # If no history, it uses u_1 for both u_1 and u_2 in the formula?
    # Actually, BDF2 step 1 with same values usually gives a reasonable first step.
    assert prob.u[0] < 1.0

    # Let's do a second step to see it uses history
    u_after_step1 = prob.u.copy()
    prob.time_step()
    assert prob.u[0] < u_after_step1[0]
    assert prob.history.length == 2
    # Verify BDF2 matches exact exp(-2*dt) accurately (confirming 2*dt factor)
    np.testing.assert_allclose(prob.u, [np.exp(-2 * dt)], rtol=1e-2)


class ScaledMassDecayEquation(Equation):
    """2 * du/dt = -u  =>  du/dt = -0.5 * u, analytical solution u(t) = u(0) * exp(-0.5 * t)."""

    def __init__(self) -> None:
        super().__init__(shape=(2,))

    def rhs(self, u: Array) -> Array:
        return -u

    def jacobian(self, u: Array) -> Matrix:
        return sp.diags([-1.0, -1.0], format="csr")

    def mass_matrix(self) -> Matrix:
        return sp.diags([2.0, 4.0], format="csr")


@pytest.mark.parametrize("stepper_cls", [Euler, RungeKutta4, RungeKuttaFehlberg45, ImplicitEuler, BDF2])
def test_non_identity_mass_matrix_all_steppers(stepper_cls: type) -> None:
    """All steppers must solve M du/dt = rhs(u) accurately when M is invertible and non-identity."""
    prob = Problem()
    prob.add_equation(ScaledMassDecayEquation())
    prob.u = np.array([1.0, 1.0])
    prob.newton_solver = MyNewtonSolver()
    prob.time_stepper = stepper_cls(dt=0.05)

    for _ in range(4):
        prob.time_step()

    t = prob.time
    expected = np.array([np.exp(-0.5 * t), np.exp(-0.25 * t)])
    np.testing.assert_allclose(prob.u, expected, rtol=3e-2)


def test_non_identity_mass_matrix_scipy_bdf() -> None:
    """Adaptive scipy BDF must also solve M du/dt = rhs(u) for invertible non-identity M."""
    prob = Problem()
    prob.add_equation(ScaledMassDecayEquation())
    prob.u = np.array([1.0, 1.0])
    prob.time_stepper = BDF(prob, dt_max=0.05)

    while prob.time < 0.2:
        prob.time_step()

    t = prob.time
    expected = np.array([np.exp(-0.5 * t), np.exp(-0.25 * t)])
    np.testing.assert_allclose(prob.u, expected, rtol=1e-4)


def _make_constrained_dae_problem() -> Problem:
    """Create a constrained DAE problem (singular mass matrix due to VolumeConstraint)."""

    class TwoVarEq(Equation):
        def __init__(self) -> None:
            super().__init__(shape=(2,))

        def rhs(self, u: Array) -> Array:
            return np.array([-u[0], -2.0 * u[1]])

        def jacobian(self, u: Array) -> Matrix:
            return sp.diags([-1.0, -2.0], format="csr")

    prob = Problem()
    eq = TwoVarEq()
    vc = VolumeConstraint(eq)
    vc.fixed_volume = 1.0  # trapezoid on x=[0,1]: 0.5 * (u0 + u1) = 1.0 => u0 + u1 = 2.0
    prob.add_equation(eq)
    prob.add_equation(vc)
    prob.u = np.array([1.5, 0.5, 0.0])
    prob.newton_solver = MyNewtonSolver()
    return prob


@pytest.mark.parametrize("stepper_cls", [Euler, RungeKutta4, RungeKuttaFehlberg45])
def test_explicit_steppers_reject_singular_mass_matrix(stepper_cls: type) -> None:
    """Explicit steppers must raise ValueError on singular mass matrices (DAEs)."""
    prob = _make_constrained_dae_problem()
    prob.time_stepper = stepper_cls(dt=0.05)
    with pytest.raises(ValueError, match="singular mass matr"):
        prob.time_step()


def test_scipy_bdf_rejects_singular_mass_matrix() -> None:
    """scipy BDF wrapper must raise ValueError on singular mass matrices (DAEs)."""
    prob = _make_constrained_dae_problem()
    with pytest.raises(ValueError, match="singular mass matr"):
        BDF(prob)


@pytest.mark.parametrize("stepper_cls", [ImplicitEuler, BDF2])
def test_implicit_steppers_solve_dae_constraints(stepper_cls: type) -> None:
    """ImplicitEuler and BDF2 must integrate DAEs while satisfying algebraic constraints."""
    prob = _make_constrained_dae_problem()
    prob.time_stepper = stepper_cls(dt=0.05)

    for _ in range(5):
        prob.time_step()
        # Volume constraint 0.5 * (u0 + u1) = 1.0 => u0 + u1 = 2.0 must hold at every step
        assert prob.u[0] + prob.u[1] == pytest.approx(2.0, abs=1e-6)
