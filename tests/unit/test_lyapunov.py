"""Unit tests for LyapunovExponentCalculator."""

from __future__ import annotations

import numpy as np
import pytest

from bice import Equation, Problem, time_steppers
from bice.core.types import Array
from bice.measure import LyapunovExponentCalculator


class LinearDiagonalEquation(Equation):
    """du/dt = diag(lambdas) * u with exact Lyapunov exponents equal to lambdas."""

    def __init__(self, lambdas: tuple[float, ...]) -> None:
        super().__init__(shape=(len(lambdas),))
        self.lambdas = np.array(lambdas, dtype=np.float64)
        self.u = np.ones(len(lambdas), dtype=np.float64)

    def rhs(self, u: Array) -> Array:
        return self.lambdas * u


class LorenzEquation(Equation):
    """Classical Lorenz system with standard chaotic parameters (sigma=10, rho=28, beta=8/3)."""

    def __init__(self, sigma: float = 10.0, rho: float = 28.0, beta: float = 8.0 / 3.0) -> None:
        super().__init__(shape=(3,))
        self.sigma = sigma
        self.rho = rho
        self.beta = beta
        self.u = np.array([1.0, 1.0, 1.0])

    def rhs(self, u: Array) -> Array:
        x, y, z = u
        return np.array(
            [
                self.sigma * (y - x),
                x * (self.rho - z) - y,
                x * y - self.beta * z,
            ]
        )


def test_lyapunov_exponents_linear_system_exact() -> None:
    """Verify LyapunovExponentCalculator recovers exact analytical exponents for a linear ODE."""
    lambdas = (0.2, -0.4, -1.5)
    prob = Problem()
    eq = LinearDiagonalEquation(lambdas)
    prob.add_equation(eq)
    prob.time_stepper = time_steppers.RungeKutta4(dt=0.05)

    calc = LyapunovExponentCalculator(prob, nexponents=3, epsilon=1e-5, nintegration_steps=4)
    # Before stepping, T == 0 => exponents are zeros
    np.testing.assert_array_equal(calc.exponents, np.zeros(3))

    # Use a deterministic rotated orthonormal basis (non-trivial overlap with all 3 eigendirections)
    # so alignment is fast and never flaky due to unlucky RNG draws
    calc.perturbations = [
        np.array([1.0, 1.0, 1.0]),
        np.array([1.0, -1.0, 0.5]),
        np.array([0.5, 1.0, -1.0]),
    ]
    calc.orthonormalize()

    # Align perturbation basis with eigendirections, then measure exact exponents
    for _ in range(60):
        calc.step()
    aligned = [v.copy() for v in calc.perturbations]
    calc = LyapunovExponentCalculator(prob, nexponents=3, epsilon=1e-5, nintegration_steps=4)
    calc.perturbations = aligned
    for _ in range(40):
        calc.step()

    np.testing.assert_allclose(np.sort(calc.exponents)[::-1], np.sort(lambdas)[::-1], atol=1e-3)


def test_lyapunov_exponents_lorenz_spectrum_and_trace() -> None:
    """Verify chaotic Lorenz spectrum signs and exact phase-space divergence sum -(sigma + 1 + beta)."""
    prob = Problem()
    lorenz = LorenzEquation()
    prob.add_equation(lorenz)
    prob.time_stepper = time_steppers.RungeKutta4(dt=0.01)

    # Integrate transient onto the attractor
    for _ in range(500):
        prob.time_step()

    # Integrate over T = 35 time units (175 * 20 * 0.01) for reliable chaotic spectrum convergence
    calc = LyapunovExponentCalculator(prob, nexponents=3, epsilon=1e-6, nintegration_steps=20)
    calc.perturbations = [
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
    ]
    for _ in range(175):
        calc.step()

    exps = np.sort(calc.exponents)[::-1]
    # Standard Lorenz exponents: ~(+0.906, 0.0, -14.572)
    assert exps[0] > 0.6
    assert abs(exps[1]) < 0.25
    assert exps[2] < -12.0
    # Sum of all exponents equals constant divergence -(sigma + 1 + beta) = -13.6667
    expected_sum = -(lorenz.sigma + 1.0 + lorenz.beta)
    assert float(np.sum(exps)) == pytest.approx(expected_sum, abs=0.2)


def test_lyapunov_regenerates_perturbations_on_ndofs_change() -> None:
    """Verify step() regenerates perturbation vectors cleanly if problem.ndofs changes."""
    prob = Problem()
    eq = LinearDiagonalEquation((-0.5, -1.0))
    prob.add_equation(eq)
    prob.time_stepper = time_steppers.RungeKutta4(dt=0.05)

    calc = LyapunovExponentCalculator(prob, nexponents=2, epsilon=1e-6, nintegration_steps=1)
    calc.step()
    assert calc.perturbations[0].size == 2

    # Resize equation to 3 DOFs
    eq.reshape((3,))
    eq.lambdas = np.array([-0.5, -1.0, -2.0])
    eq.u = np.ones(3)
    calc.step()
    assert calc.perturbations[0].size == 3
