"""Unit tests for FiniteDifferencesEquation (1D/2D, BCs, adapt) and PseudospectralEquation."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from bice.core.types import Array
from bice.pde.finite_differences import (
    AffineOperator,
    DirichletBC,
    FDBoundaryConditions,
    FiniteDifferencesEquation,
    NeumannBC,
    NoBoundaryConditions,
    PeriodicBC,
    RobinBC,
)
from bice.pde.pde import PartialDifferentialEquation
from bice.pde.pseudospectral import PseudospectralEquation


class SimpleFDEq(FiniteDifferencesEquation):
    """Minimal concrete FiniteDifferencesEquation for testing discretization helpers."""

    def rhs(self, u: Array) -> Array:
        assert self.laplace is not None
        if isinstance(self.laplace, AffineOperator):
            return np.asarray(self.laplace(u))
        return np.asarray(self.laplace.dot(u.ravel())).reshape(u.shape)


def test_pde_base_spatial_dimension_and_du_dt() -> None:
    """Verify PartialDifferentialEquation spatial_dimension, du_dt, and abstract du_dx."""

    class BasicPDE(PartialDifferentialEquation):
        def rhs(self, u: Array) -> Array:
            return -2.0 * u

    pde = BasicPDE(shape=(5,))
    assert pde.spatial_dimension == 1
    pde.u = np.ones(5)
    np.testing.assert_allclose(pde.du_dt(), -2.0 * np.ones(5))
    np.testing.assert_allclose(pde.du_dt(np.full(5, 3.0)), -6.0 * np.ones(5))

    pde.x = None
    assert pde.spatial_dimension == 0
    pde.x = np.zeros((3, 4))
    assert pde.spatial_dimension == 2

    with pytest.raises(NotImplementedError):
        pde.du_dx()


def test_fd_1d_periodic_bc_derivatives() -> None:
    """Verify 1D PeriodicBC nabla and laplace match analytical derivatives on periodic functions."""
    N = 100
    L = 2.0 * np.pi
    eq = SimpleFDEq(shape=(N,))
    eq.x = [np.linspace(0.0, L, N, endpoint=False)]
    eq.bc = PeriodicBC()
    eq.build_FD_matrices(approx_order=4)

    x = eq.x[0]
    u = np.sin(x) + 0.5 * np.cos(2.0 * x)
    du_exact = np.cos(x) - np.sin(2.0 * x)
    d2u_exact = -np.sin(x) - 2.0 * np.cos(2.0 * x)

    assert isinstance(eq.nabla, AffineOperator)
    assert isinstance(eq.laplace, AffineOperator)
    assert eq.nabla.is_linear()
    assert eq.laplace.is_linear()

    np.testing.assert_allclose(eq.du_dx(u), du_exact, atol=1e-5)
    np.testing.assert_allclose(eq.laplace(u), d2u_exact, atol=1e-4)
    np.testing.assert_allclose(eq.nabla.dot(u), du_exact, atol=1e-5)
    # Calling AffineOperator with u=None returns the linear matrix Q
    assert eq.nabla() is eq.nabla.Q


def test_fd_1d_dirichlet_neumann_robin_and_no_bc() -> None:
    """Verify DirichletBC (homogeneous & inhomogeneous), NeumannBC, RobinBC, and NoBoundaryConditions."""
    N = 80
    # Interior grid points matching ghost-node placement at x=0 and x=1
    dx = 1.0 / (N + 1)
    x = np.linspace(dx, 1.0 - dx, N)

    # 1. Homogeneous Dirichlet: u(x) = sin(pi * x), u(0)=u(1)=0
    eq_d0 = SimpleFDEq(shape=(N,))
    eq_d0.x = [x]
    eq_d0.bc = DirichletBC((0.0, 0.0))
    eq_d0.build_FD_matrices(approx_order=2)
    u = np.sin(np.pi * x)
    assert isinstance(eq_d0.laplace, AffineOperator)
    assert eq_d0.laplace.is_linear()
    np.testing.assert_allclose(eq_d0.laplace(u), -(np.pi**2) * u, rtol=1e-2, atol=1e-2)

    # 2. Inhomogeneous Dirichlet: u(x) = 2x + 3, u(0)=3, u(1)=5 => u'=2, u''=0
    eq_d1 = SimpleFDEq(shape=(N,))
    eq_d1.x = [x]
    eq_d1.bc = DirichletBC((3.0, 5.0))
    eq_d1.build_FD_matrices(approx_order=2)
    u_lin = 2.0 * x + 3.0
    assert isinstance(eq_d1.nabla, AffineOperator)
    assert isinstance(eq_d1.laplace, AffineOperator)
    assert not eq_d1.nabla.is_linear()
    np.testing.assert_allclose(eq_d1.nabla(u_lin), np.full(N, 2.0), atol=1e-10)
    np.testing.assert_allclose(eq_d1.laplace(u_lin), np.zeros(N), atol=1e-9)

    # 3. Homogeneous Neumann: u(x) = cos(pi * x), u'(0)=u'(1)=0
    eq_n = SimpleFDEq(shape=(N,))
    eq_n.x = [x]
    eq_n.bc = NeumannBC((0.0, 0.0))
    eq_n.build_FD_matrices(approx_order=2)
    u_cos = np.cos(np.pi * x)
    assert isinstance(eq_n.laplace, AffineOperator)
    np.testing.assert_allclose(eq_n.laplace(u_cos), -(np.pi**2) * u_cos, rtol=2e-2, atol=0.15)

    # 4. General RobinBC: a*u + b*u' = c on u(x) = x + 1 (u'=1, u(0)=1, u(1)=2)
    # Left (x=0): 1*u(0) + 2*u'(0) = 3; Right (x=1): 1*u(1) + 2*u'(1) = 4
    eq_r = SimpleFDEq(shape=(N,))
    eq_r.x = [x]
    eq_r.bc = RobinBC(a=(1.0, 1.0), b=(2.0, 2.0), c=(3.0, 4.0))
    eq_r.build_FD_matrices(approx_order=2)
    u_rob = x + 1.0
    assert isinstance(eq_r.nabla, AffineOperator)
    assert isinstance(eq_r.laplace, AffineOperator)
    np.testing.assert_allclose(eq_r.nabla(u_rob), np.ones(N), atol=1e-9)
    np.testing.assert_allclose(eq_r.laplace(u_rob), np.zeros(N), atol=1e-8)

    # 5. NoBoundaryConditions: one-sided stencils on quadratic u = x^2 => u' = 2x, u'' = 2
    eq_no = SimpleFDEq(shape=(N,))
    eq_no.x = [np.linspace(0.0, 1.0, N)]
    eq_no.bc = NoBoundaryConditions()
    eq_no.build_FD_matrices(approx_order=2)
    x_no = eq_no.x[0]
    assert isinstance(eq_no.nabla, AffineOperator)
    assert isinstance(eq_no.laplace, AffineOperator)
    np.testing.assert_allclose(eq_no.nabla(x_no**2), 2.0 * x_no, atol=1e-10)
    np.testing.assert_allclose(eq_no.laplace(x_no**2), np.full(N, 2.0), atol=1e-8)

    # 6. Base FDBoundaryConditions default pad / pad_x
    base_bc = FDBoundaryConditions()
    base_bc.update(x, approx_order=1)
    assert base_bc.pad(u).size == N + 2
    assert base_bc.pad_x(x).size == N + 2


def test_fd_2d_periodic_operators_and_errors() -> None:
    """Verify 2D Kronecker FD nabla/laplace accuracy and error handling for >2D / inhomogeneous 2D."""
    Nx, Ny = 32, 24
    Lx, Ly = 2.0 * np.pi, 2.0 * np.pi
    eq = SimpleFDEq(shape=(Ny, Nx))
    x = np.linspace(0.0, Lx, Nx, endpoint=False)
    y = np.linspace(0.0, Ly, Ny, endpoint=False)
    eq.x = [x, y]
    eq.bc = PeriodicBC()
    eq.build_FD_matrices(approx_order=2)

    X, Y = np.meshgrid(x, y)  # shape (Ny, Nx), row-major flattening matches kron(Iy, Dx)
    u = np.sin(X) * np.cos(Y)
    u_flat = u.ravel()

    assert isinstance(eq.nabla, list)
    assert sp.issparse(eq.laplace)
    np.testing.assert_allclose(eq.du_dx(u_flat, direction=0), (np.cos(X) * np.cos(Y)).ravel(), atol=2e-2)
    np.testing.assert_allclose(eq.du_dx(u_flat, direction=1), (-np.sin(X) * np.sin(Y)).ravel(), atol=3e-2)
    np.testing.assert_allclose(eq.laplace.dot(u_flat), (-2.0 * u).ravel(), atol=5e-2)

    # 2D adapt() returns None (unsupported)
    assert eq.adapt() is None

    # Inhomogeneous BC in 2D raises NotImplementedError
    eq_inhom = SimpleFDEq(shape=(8, 8))
    eq_inhom.x = [np.linspace(0.1, 0.9, 8), np.linspace(0.1, 0.9, 8)]
    eq_inhom.bc = DirichletBC((1.0, 2.0))
    with pytest.raises(NotImplementedError):
        eq_inhom.build_FD_matrices()

    # 3D raises NotImplementedError
    eq_3d = SimpleFDEq(shape=(4, 4, 4))
    eq_3d.x = [np.linspace(0, 1, 4), np.linspace(0, 1, 4), np.linspace(0, 1, 4)]
    eq_3d.bc = PeriodicBC()
    with pytest.raises(NotImplementedError):
        eq_3d.build_FD_matrices()


def test_fd_1d_adapt_refinement_coarsening_and_save_load() -> None:
    """Verify 1D mesh adaption (single-var, multi-var, complex, history) and save/load."""
    N = 41
    eq = SimpleFDEq(shape=(N,))
    eq.x = [np.linspace(-10.0, 10.0, N)]
    eq.bc = NeumannBC((0.0, 0.0))
    eq.build_FD_matrices(approx_order=2)
    # Sharp localized peak at x=0, flat tails elsewhere -> triggers both refinement and coarsening
    eq.u = np.exp(-(eq.x[0] ** 2) / 0.5)
    eq.u_history = [eq.u.copy()]
    eq.min_refinement_error = 1e-3
    eq.max_refinement_error = 0.2

    res = eq.adapt()
    assert res is not None
    err_min, err_max = res
    assert err_max > err_min
    assert eq.x is not None
    assert eq.u.size == eq.x[0].size
    assert eq.u_history[0].size == eq.x[0].size
    # Peak value near x=0 preserved
    assert float(np.max(eq.u)) == pytest.approx(1.0, abs=0.1)

    # Save / load roundtrip
    saved = eq.save()
    assert "x" in saved and "u" in saved
    x_saved = eq.x[0].copy()
    u_saved = eq.u.copy()
    eq.x = [np.array([0.0])]
    eq.u = np.array([0.0])
    eq.load(saved)
    np.testing.assert_array_equal(eq.x[0], x_saved)
    np.testing.assert_array_equal(eq.u, u_saved)

    # Multi-variable & complex adaption
    eq_mv = SimpleFDEq(shape=(2, 30))
    eq_mv.x = [np.linspace(-5.0, 5.0, 30)]
    eq_mv.bc = NeumannBC((0.0, 0.0))
    eq_mv.build_FD_matrices(approx_order=2)
    x0 = eq_mv.x[0]
    eq_mv.u = np.array([np.exp(-(x0**2)), (1.0 + 0.5j) * np.exp(-(x0**2))])
    eq_mv.u_history = [eq_mv.u.copy()]
    eq_mv.min_refinement_error = 1e-3
    eq_mv.max_refinement_error = 0.2
    eq_mv.adapt()
    assert eq_mv.u.shape == (2, eq_mv.x[0].size)
    assert np.iscomplexobj(eq_mv.u)
    assert eq_mv.u_history[0].shape == eq_mv.u.shape


def test_pseudospectral_1d_2d_3d_kvectors_and_derivatives() -> None:
    """Verify PseudospectralEquation.build_kvectors in 1D, 2D, and 3D for both fft and rfft."""

    class SpectralEq(PseudospectralEquation):
        def rhs(self, u: Array) -> Array:
            return u

    # 1D: fft and rfft
    N = 64
    L = 2.0 * np.pi
    # Note: build_kvectors uses Lx = x[-1] - x[0], so spacing dx = Lx / N when x spans [0, L]
    eq1 = SpectralEq(shape=(N,))
    eq1.x = [np.linspace(0.0, L, N, endpoint=False)]
    # Make x[-1] - x[0] match periodic domain length via dx = L/N:
    # Actually test the exact wavevector formula by differentiating sin(2*pi*x / Lx)
    eq1.build_kvectors(real_fft=False)
    assert eq1.k is not None and eq1.ksquare is not None
    Lx = eq1.x[0][-1] - eq1.x[0][0]
    # Grid spacing implied by build_kvectors is d = Lx / N
    x_grid = np.arange(N) * (Lx / N)
    u1 = np.sin(2.0 * np.pi * x_grid / Lx)
    du1_spectral = np.fft.ifft(1j * eq1.k[0] * np.fft.fft(u1)).real
    du1_exact = (2.0 * np.pi / Lx) * np.cos(2.0 * np.pi * x_grid / Lx)
    np.testing.assert_allclose(du1_spectral, du1_exact, atol=1e-12)

    eq1.build_kvectors(real_fft=True)
    assert eq1.k is not None and eq1.k[0].size == N // 2 + 1
    d2u1_spectral = np.fft.irfft(-eq1.ksquare * np.fft.rfft(u1), n=N)
    d2u1_exact = -((2.0 * np.pi / Lx) ** 2) * u1
    np.testing.assert_allclose(d2u1_spectral, d2u1_exact, atol=1e-12)

    # 2D: fft and rfft
    Nx, Ny = 16, 12
    eq2 = SpectralEq(shape=(Ny, Nx))
    eq2.x = [np.linspace(0.0, 2.0 * np.pi, Nx), np.linspace(0.0, 2.0 * np.pi, Ny)]
    eq2.build_kvectors(real_fft=False)
    assert eq2.k is not None and eq2.ksquare is not None
    assert len(eq2.k) == 2
    assert eq2.ksquare.shape == (Ny, Nx)

    eq2.build_kvectors(real_fft=True)
    assert eq2.k is not None and eq2.ksquare is not None
    assert eq2.ksquare.shape == (Ny, Nx // 2 + 1)

    # 3D: fft and rfft
    Nz = 8
    eq3 = SpectralEq(shape=(Ny, Nx, Nz))
    eq3.x = [np.linspace(0.0, 1.0, Nx), np.linspace(0.0, 1.0, Ny), np.linspace(0.0, 1.0, Nz)]
    eq3.build_kvectors(real_fft=False)
    assert eq3.k is not None and eq3.ksquare is not None
    assert len(eq3.k) == 3
    assert eq3.ksquare.shape == (Ny, Nx, Nz)

    eq3.build_kvectors(real_fft=True)
    assert eq3.k is not None and eq3.ksquare is not None
    assert eq3.ksquare.shape == (Ny, Nx // 2 + 1, Nz)
