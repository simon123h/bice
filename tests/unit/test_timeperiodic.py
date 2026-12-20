"""Unit tests for TimePeriodicOrbitHandler (ddt, monodromy, Floquet multipliers, adapt)."""

import numpy as np
import pytest

from bice.continuation.timeperiodic import TimePeriodicOrbitHandler
from bice.core.equation import Equation
from bice.core.types import Array, Matrix


class StuartLandauEquation(Equation):
    """
    Stuart-Landau Hopf normal form:
      dx/dt = mu * x - omega * y - x * (x^2 + y^2)
      dy/dt = omega * x + mu * y - y * (x^2 + y^2)

    Exact limit cycle for mu > 0:
      r = sqrt(mu), T = 2*pi / omega
      Exact Floquet multipliers: 1 and exp(-2 * mu * T).
    """

    def __init__(self, mu: float = 0.5, omega: float = 2.0) -> None:
        super().__init__(shape=(2,))
        self.mu = mu
        self.omega = omega

    def rhs(self, u: Array) -> Array:
        x, y = u
        r2 = x * x + y * y
        return np.array(
            [
                self.mu * x - self.omega * y - x * r2,
                self.omega * x + self.mu * y - y * r2,
            ]
        )

    def jacobian(self, u: Array) -> Matrix:
        x, y = u
        r2 = x * x + y * y
        return np.array(
            [
                [self.mu - r2 - 2 * x * x, -self.omega - 2 * x * y],
                [self.omega - 2 * x * y, self.mu - r2 - 2 * y * y],
            ]
        )


class StuartLandauWithDampedOscillator(Equation):
    """
    4D system: Stuart-Landau limit cycle in (x, y) + independent damped oscillator in (z, w).
    The (z, w) modes give a complex conjugate pair of Floquet multipliers:
      exp((-gamma +- i * nu) * T).
    """

    def __init__(self, mu: float = 0.5, omega: float = 2.0, gamma: float = 0.3, nu: float = 1.1) -> None:
        super().__init__(shape=(4,))
        self.mu = mu
        self.omega = omega
        self.gamma = gamma
        self.nu = nu

    def rhs(self, u: Array) -> Array:
        x, y, z, w = u
        r2 = x * x + y * y
        return np.array(
            [
                self.mu * x - self.omega * y - x * r2,
                self.omega * x + self.mu * y - y * r2,
                -self.gamma * z - self.nu * w,
                self.nu * z - self.gamma * w,
            ]
        )

    def jacobian(self, u: Array) -> Matrix:
        x, y, _, _ = u
        r2 = x * x + y * y
        return np.array(
            [
                [self.mu - r2 - 2 * x * x, -self.omega - 2 * x * y, 0.0, 0.0],
                [self.omega - 2 * x * y, self.mu - r2 - 2 * y * y, 0.0, 0.0],
                [0.0, 0.0, -self.gamma, -self.nu],
                [0.0, 0.0, self.nu, -self.gamma],
            ]
        )


def test_ddt_matrix_uniform_and_nonuniform() -> None:
    """Verify build_ddt_matrix differentiates smooth periodic functions accurately on uniform and non-uniform grids."""
    eq = StuartLandauEquation()
    Nt = 40
    handler = TimePeriodicOrbitHandler(eq, T=1.0, Nt=Nt)

    # 1. Uniform grid
    t_unif = handler.t
    f_unif = np.sin(2.0 * np.pi * t_unif)
    df_exact = 2.0 * np.pi * np.cos(2.0 * np.pi * t_unif)
    np.testing.assert_allclose(handler.ddt.dot(f_unif), df_exact, atol=1e-6)

    # 2. Non-uniform periodic grid
    raw_dt = 1.0 + 0.4 * np.sin(2.0 * np.pi * np.arange(Nt) / Nt)
    handler.dt = raw_dt / np.sum(raw_dt)
    handler.ddt = handler.build_ddt_matrix()

    t_nonunif = handler.t
    f_nonunif = np.sin(2.0 * np.pi * t_nonunif)
    df_nonunif_exact = 2.0 * np.pi * np.cos(2.0 * np.pi * t_nonunif)
    np.testing.assert_allclose(handler.ddt.dot(f_nonunif), df_nonunif_exact, atol=1e-5)


def test_stuart_landau_floquet_multipliers_analytical() -> None:
    """Verify monodromy matrix and Floquet multipliers match analytical values for Stuart-Landau."""
    mu = 0.5
    omega = 2.0
    T = 2.0 * np.pi / omega
    Nt = 160

    eq = StuartLandauEquation(mu=mu, omega=omega)
    handler = TimePeriodicOrbitHandler(eq, T=T, Nt=Nt)

    r = np.sqrt(mu)
    t_norm = handler.t
    orbit = np.column_stack([r * np.cos(2.0 * np.pi * t_norm), r * np.sin(2.0 * np.pi * t_norm)])
    handler.u = np.append(orbit.ravel(), T)

    # Residual of exact orbit should be ~0
    res = handler.rhs(handler.u)
    np.testing.assert_allclose(res[:-1], 0.0, atol=1e-6)

    # Analytical Floquet multipliers: 1.0 and exp(-2 * mu * T)
    multipliers = handler.floquet_multipliers(use_cache=False)
    expected = np.array([1.0, np.exp(-2.0 * mu * T)])
    np.testing.assert_allclose(np.sort(np.abs(multipliers)), np.sort(expected), rtol=2e-3, atol=1e-4)

    # Also verify matrix-free monodromy_operator matches monodromy_matrix
    mon_mat = handler.monodromy_matrix(use_cache=False)
    mon_op = handler.monodromy_operator(use_cache=False)
    v = np.array([0.7, -0.3])
    np.testing.assert_allclose(mon_op.matvec(v), mon_mat @ v, rtol=1e-12, atol=1e-12)


def test_complex_floquet_multipliers_preserved() -> None:
    """Verify complex conjugate Floquet multipliers keep their imaginary parts."""
    mu, omega, gamma, nu = 0.5, 2.0, 0.3, 1.1
    T = 2.0 * np.pi / omega
    Nt = 80

    eq = StuartLandauWithDampedOscillator(mu=mu, omega=omega, gamma=gamma, nu=nu)
    handler = TimePeriodicOrbitHandler(eq, T=T, Nt=Nt)

    r = np.sqrt(mu)
    t_norm = handler.t
    orbit = np.column_stack(
        [
            r * np.cos(2.0 * np.pi * t_norm),
            r * np.sin(2.0 * np.pi * t_norm),
            np.zeros(Nt),
            np.zeros(Nt),
        ]
    )
    handler.u = np.append(orbit.ravel(), T)

    multipliers = handler.floquet_multipliers(use_cache=False)
    assert np.iscomplexobj(multipliers)
    assert np.max(np.abs(multipliers.imag)) > 0.1

    expected = np.array(
        [
            1.0 + 0.0j,
            np.exp(-2.0 * mu * T) + 0.0j,
            np.exp((-gamma + 1j * nu) * T),
            np.exp((-gamma - 1j * nu) * T),
        ]
    )
    # Compare sorted by (real, imag)
    got_sorted = multipliers[np.lexsort((multipliers.imag, multipliers.real))]
    exp_sorted = expected[np.lexsort((expected.imag, expected.real))]
    np.testing.assert_allclose(got_sorted, exp_sorted, rtol=2e-3, atol=2e-3)


def test_adapt_preserves_normalized_period_and_ddt_accuracy() -> None:
    """Verify adapt() preserves sum(dt) == 1 and rebuilds a consistent non-uniform ddt."""
    eq = StuartLandauEquation()
    T = np.pi
    Nt = 30
    handler = TimePeriodicOrbitHandler(eq, T=T, Nt=Nt)
    r = np.sqrt(eq.mu)
    t_norm = handler.t
    orbit = np.column_stack([r * np.cos(2.0 * np.pi * t_norm), r * np.sin(2.0 * np.pi * t_norm)])
    handler.u = np.append(orbit.ravel(), T)

    # Trigger refinement by setting low max_error
    handler.adapt(min_error=1e-6, max_error=1.0, min_steps=10, max_steps=100)
    assert handler.Nt > Nt
    assert np.sum(handler.dt) == pytest.approx(1.0)
    # Differentiating sin(2*pi*t) on adapted non-uniform grid remains accurate
    t_adapted = handler.t
    np.testing.assert_allclose(
        handler.ddt.dot(np.sin(2.0 * np.pi * t_adapted)),
        2.0 * np.pi * np.cos(2.0 * np.pi * t_adapted),
        atol=1e-4,
    )
