"""Unit tests for VolumeConstraint and TranslationConstraint residuals and analytical Jacobians."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from bice.continuation.constraints import TranslationConstraint, VolumeConstraint
from bice.core.derivatives import dense_fd_jacobian
from bice.core.equation import EquationGroup
from bice.core.types import Array
from bice.pde.finite_differences import AffineOperator, DirichletBC, FiniteDifferencesEquation, PeriodicBC
from bice.pde.pde import PartialDifferentialEquation


class Dummy1DFDEq(FiniteDifferencesEquation):
    """Simple 1D FD equation (single- or multi-variable)."""

    def __init__(self, shape: tuple[int, ...], x: Array, bc: object | None = None) -> None:
        super().__init__(shape=shape)
        self.x = [x]
        self.bc = bc if bc is not None else PeriodicBC()  # type: ignore[assignment]
        self.build_FD_matrices(approx_order=2)

    def rhs(self, u: Array) -> Array:
        return np.zeros_like(u)


class Dummy2DFDEq(FiniteDifferencesEquation):
    """Simple 2D FD equation."""

    def __init__(self, Nx: int, Ny: int) -> None:
        super().__init__(shape=(Ny, Nx))
        self.x = [np.linspace(0.0, 2.0 * np.pi, Nx, endpoint=False), np.linspace(0.0, 2.0 * np.pi, Ny, endpoint=False)]
        self.bc = PeriodicBC()
        self.build_FD_matrices(approx_order=2)

    def rhs(self, u: Array) -> Array:
        return np.zeros_like(u)


def _assert_jacobian_matches_fd(constraint: VolumeConstraint | TranslationConstraint, u: Array) -> None:
    """Compare constraint.jacobian(u) against central finite differences of constraint.rhs(u)."""
    J_ana = constraint.jacobian(u)
    J_ana_dense = J_ana.toarray() if sp.issparse(J_ana) else np.asarray(J_ana)
    J_fd = dense_fd_jacobian(constraint.rhs, u, method="central")
    np.testing.assert_allclose(J_ana_dense, J_fd, rtol=1e-6, atol=1e-7)


def test_volume_constraint_conserved_and_fixed_single_var() -> None:
    """Verify VolumeConstraint (fixed_volume=None and float, non-uniform grid) residual and analytical Jacobian."""
    # Non-uniform 1D grid
    x = np.array([0.0, 0.1, 0.35, 0.8, 1.0, 1.5, 2.0])
    eq = Dummy1DFDEq((x.size,), x)
    eq.u = np.sin(x) + 1.0
    eq.u_history = [eq.u.copy()]

    vc = VolumeConstraint(eq)
    group = EquationGroup([eq, vc])
    assert vc.mass_matrix() == 0.0

    # 1. Conserved mode (fixed_volume=None)
    u_test = group.u.copy()
    u_test[: x.size] += 0.2 * np.cos(x)
    u_test[-1] = 0.7
    _assert_jacobian_matches_fd(vc, u_test)
    res = vc.rhs(u_test)
    assert res[-1] == pytest.approx(np.mean(u_test[: x.size] - eq.u_history[0]))
    np.testing.assert_allclose(res[: x.size], 0.7)

    # 2. Fixed volume mode (non-uniform trapezoidal weights)
    vc.fixed_volume = 2.5
    _assert_jacobian_matches_fd(vc, u_test)
    res_fixed = vc.rhs(u_test)
    assert res_fixed[-1] == pytest.approx(np.trapezoid(u_test[: x.size], x) - 2.5)


def test_volume_constraint_multivariable_slice() -> None:
    """Verify VolumeConstraint with variable=1 slices unknowns, history, and Jacobian correctly."""
    x = np.linspace(0.0, 2.0, 8)
    eq = Dummy1DFDEq((2, x.size), x)
    eq.u = np.array([np.ones_like(x), np.sin(x) + 1.5])
    eq.u_history = [eq.u.copy()]

    vc = VolumeConstraint(eq, variable=1)
    group = EquationGroup([eq, vc])

    u_test = group.u.copy()
    u_test[x.size : 2 * x.size] += 0.3
    u_test[-1] = -0.4

    # Conserved mode with u_history populated on a 2-variable equation
    _assert_jacobian_matches_fd(vc, u_test)
    res = vc.rhs(u_test)
    # Variable 0 must be untouched; variable 1 gets Lagrange multiplier -0.4
    np.testing.assert_allclose(res[: x.size], 0.0)
    np.testing.assert_allclose(res[x.size : 2 * x.size], -0.4)
    assert res[-1] == pytest.approx(0.3)

    # Fixed volume mode on variable 1
    vc.fixed_volume = 3.0
    _assert_jacobian_matches_fd(vc, u_test)


def test_translation_constraint_1d_periodic_and_inhomogeneous_dirichlet() -> None:
    """Verify TranslationConstraint residual and analytical Jacobian in 1D (linear & affine operators)."""
    N = 16
    x = np.linspace(0.0, 2.0 * np.pi, N, endpoint=False)
    eq = Dummy1DFDEq((N,), x, bc=PeriodicBC())
    eq.u = np.exp(-((x - np.pi) ** 2))

    tc = TranslationConstraint(eq, direction=0)
    group = EquationGroup([eq, tc])
    assert tc.mass_matrix() == 0.0

    u_test = group.u.copy()
    u_test[:N] = np.exp(-((x - np.pi - 0.1) ** 2))
    u_test[-1] = 0.25  # velocity
    _assert_jacobian_matches_fd(tc, u_test)

    # Also test inhomogeneous DirichletBC (non-zero AffineOperator.G!)
    x_d = np.linspace(0.1, 0.9, 10)
    eq_d = Dummy1DFDEq((10,), x_d, bc=DirichletBC((1.0, 2.0)))
    assert isinstance(eq_d.nabla, AffineOperator) and not eq_d.nabla.is_linear()
    eq_d.u = 1.0 + x_d
    tc_d = TranslationConstraint(eq_d, direction=0)
    group_d = EquationGroup([eq_d, tc_d])
    u_d = group_d.u.copy()
    u_d[:10] += 0.1 * np.sin(np.pi * x_d)
    u_d[-1] = -0.3
    _assert_jacobian_matches_fd(tc_d, u_d)


def test_translation_constraint_2d_and_multivariable() -> None:
    """Verify TranslationConstraint analytical Jacobian in 2D (x and y) and multi-variable 1D."""
    # 2D x and y directions
    eq2 = Dummy2DFDEq(Nx=8, Ny=6)
    X, Y = np.meshgrid(eq2.x[0], eq2.x[1])  # type: ignore[index]
    eq2.u = np.sin(X) * np.cos(Y)

    tc_x = TranslationConstraint(eq2, direction=0)
    tc_y = TranslationConstraint(eq2, direction=1)
    group2 = EquationGroup([eq2, tc_x, tc_y])

    u2 = group2.u.copy()
    u2[: eq2.ndofs] += 0.05 * np.cos(X + Y).ravel()
    u2[-2] = 0.15
    u2[-1] = -0.2
    _assert_jacobian_matches_fd(tc_x, u2)
    _assert_jacobian_matches_fd(tc_y, u2)

    # Multi-variable 1D (variable=1)
    N = 12
    x = np.linspace(0.0, 2.0 * np.pi, N, endpoint=False)
    eq_mv = Dummy1DFDEq((2, N), x, bc=PeriodicBC())
    eq_mv.u = np.array([np.cos(x), np.sin(x)])
    tc_mv = TranslationConstraint(eq_mv, variable=1, direction=0)
    group_mv = EquationGroup([eq_mv, tc_mv])

    u_mv = group_mv.u.copy()
    u_mv[N : 2 * N] = np.sin(x + 0.1)
    u_mv[-1] = 0.4
    _assert_jacobian_matches_fd(tc_mv, u_mv)


def test_translation_constraint_fallback_without_nabla() -> None:
    """Verify TranslationConstraint falls back cleanly to np.gradient and FD Jacobian when nabla is absent."""

    class GenericPDE(PartialDifferentialEquation):
        def __init__(self, N: int) -> None:
            super().__init__(shape=(N,))
            self.x = [np.linspace(0.0, 2.0 * np.pi, N)]

        def rhs(self, u: Array) -> Array:
            return np.zeros_like(u)

        def du_dx(self, u: Array | None = None, direction: int = 0) -> Array:
            raise AttributeError("No explicit du_dx")

    eq = GenericPDE(10)
    assert eq.x is not None
    eq.u = np.sin(eq.x[0])  # type: ignore[index]
    tc = TranslationConstraint(eq, direction=0)
    group = EquationGroup([eq, tc])

    u_test = group.u.copy()
    u_test[:10] = np.sin(eq.x[0] + 0.1)  # type: ignore[index]
    u_test[-1] = 0.2
    _assert_jacobian_matches_fd(tc, u_test)
