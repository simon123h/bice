"""Unit tests for BifurcationConstraint in bice.continuation.bifurcations."""

from __future__ import annotations

import matplotlib
import numpy as np
import pytest

from bice import Equation, Problem
from bice.continuation.bifurcations import BifurcationConstraint
from bice.core.types import Array, Matrix

matplotlib.use("Agg")


class _CubicFoldEquation(Equation):
    """Scalar fold equation u^2 - mu = 0 with analytical Jacobian."""

    def __init__(self, u0: float = 0.0, mu: float = 0.0) -> None:
        super().__init__(shape=(1,))
        self.u = np.array([u0], dtype=np.float64)
        self.mu = mu

    def rhs(self, u: Array) -> Array:
        return np.asarray(u**2 - self.mu, dtype=np.float64)

    def jacobian(self, u: Array) -> Matrix:
        return np.array([[2.0 * u[0]]], dtype=np.float64)


def test_bifurcation_constraint_residual_jacobian_and_mass() -> None:
    """Verify BifurcationConstraint evaluates residual, FD Jacobian, and zero mass."""
    eq = _CubicFoldEquation(u0=0.0, mu=0.0)
    problem = Problem()
    problem.add_equation(eq)

    constraint = BifurcationConstraint(phi=np.array([2.0]), free_parameter=(eq, "mu"))
    problem.add_equation(constraint)

    # Initial phi is normalized to unit length and mu is appended
    np.testing.assert_allclose(constraint.u, [1.0, 0.0])
    assert constraint.mass_matrix() == 0.0

    # At u = 0, phi = 1: Gu = [[0]], res1 = [0], res2 = 1*1 - 1 = 0
    u_all = problem.u
    rhs = constraint.rhs(u_all)
    np.testing.assert_allclose(rhs, [0.0, 0.0, 0.0])

    # Away from u = 0, Gu = [[2*u]], so res1 = [2*u * phi]
    u_perturbed = np.array([0.5, 1.0, 0.0])
    rhs_p = constraint.rhs(u_perturbed)
    np.testing.assert_allclose(rhs_p[1:], [1.0, 0.0])

    # Jacobian returns finite-difference approximation of constraint
    J = constraint.jacobian(u_perturbed)
    assert isinstance(J, np.ndarray)
    assert J.shape == (3, 3)


def test_bifurcation_constraint_helpers_and_dimension_mismatch() -> None:
    """Verify parameter sync helpers, no-op plot, and dimension mismatch error."""
    import matplotlib.pyplot as plt

    eq = _CubicFoldEquation(u0=0.0, mu=0.25)
    problem = Problem()
    problem.add_equation(eq)

    # Wrong phi dimension (2 instead of 1) triggers ValueError in rhs
    bad_constraint = BifurcationConstraint(phi=np.array([1.0, 0.0]), free_parameter=(eq, "mu"))
    problem.add_equation(bad_constraint)
    with pytest.raises(ValueError, match="dimension of the problem"):
        bad_constraint.rhs(problem.u)

    # Parameter sync helpers update the referenced parameter attribute
    bad_constraint.actions_before_evaluation(np.array([0.0, 1.0, 0.0, 1.5]))
    assert eq.mu == pytest.approx(1.5)
    bad_constraint.u[-1] = -0.75
    bad_constraint.actions_after_newton_solve()
    assert eq.mu == pytest.approx(-0.75)

    # plot() is a clean no-op
    fig, ax = plt.subplots()
    bad_constraint.plot(ax)
    plt.close(fig)
