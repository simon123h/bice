"""Analytical ODE and 1D/2D PDE continuation integration benchmarks."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from bice import ContinuationProblem, Equation, ParameterSet, Problem
from bice.continuation import TimePeriodicOrbitHandler
from bice.core.types import Array, Matrix
from bice.pde.finite_differences import AffineOperator, DirichletBC, FiniteDifferencesEquation


class PitchforkEquation(Equation):
    """Supercritical pitchfork normal form: 0 = r * u - u^3."""

    def __init__(self, r: float = -0.35) -> None:
        super().__init__(shape=(1,))
        self.r = r
        self.u = np.array([0.0])

    def rhs(self, u: Array) -> Array:
        return self.r * u - u**3

    def jacobian(self, u: Array) -> Matrix:
        return np.asarray([[self.r - 3.0 * u[0] ** 2]])


def test_benchmark_pitchfork_bifurcation_and_branch_switching() -> None:
    """Detect pitchfork BP at r=0, switch off trivial branch, and verify exact branch u = +-sqrt(r)."""
    prob = Problem()
    eq = PitchforkEquation(r=-0.35)
    prob.add_equation(eq)
    prob.continuation_parameter = (eq, "r")
    prob.settings.neigs = None
    prob.settings.always_locate_bifurcations = True
    prob.continuation_stepper.ds = 0.1
    prob.continuation_stepper.adapt_stepsize = False

    for _ in range(7):
        prob.continuation_step()

    bifs = prob.bifurcation_diagram.active_branch.bifurcations()
    assert len(bifs) == 1
    assert bifs[0].p == pytest.approx(0.0, abs=1e-4)

    # Switch off trivial branch u = 0 onto nontrivial supercritical branch
    prob.load(bifs[0])
    prob.solve_eigenproblem()
    assert prob.switch_branch(amplitude=0.2, locate=False)
    # Perturb r into r > 0 (so u=0.2 is in the nontrivial basin > sqrt(r/3)) and relax via Newton
    prob.set_continuation_parameter(0.05)
    prob.newton_solve()
    assert abs(prob.u[0]) == pytest.approx(np.sqrt(0.05), rel=1e-5)

    # Continue nontrivial branch and verify exact analytical solution u^2 = r and stability
    prob.continuation_stepper.ds = 0.1
    for _ in range(10):
        prob.continuation_step()
        r = prob.get_continuation_parameter()
        if r > 0:
            assert abs(prob.u[0]) == pytest.approx(np.sqrt(r), rel=1e-6)
            assert prob.bifurcation_diagram.current_solution().is_stable() is True


class Bratu1DFDEquation(FiniteDifferencesEquation):
    """
    1D Bratu-Gelfand BVP:
      u'' + lambda * exp(u) = 0 on (0, 1), u(0) = u(1) = 0.

    Classical fold point occurs at lambda_c = 3.513830719...
    """

    def __init__(self, N: int = 60) -> None:
        super().__init__(shape=(N,))
        dx = 1.0 / (N + 1)
        self.x = [np.linspace(dx, 1.0 - dx, N)]
        self.bc = DirichletBC((0.0, 0.0))
        self.build_FD_matrices(approx_order=2)
        self.set_stencil_sparsity(max_derivative_order=2)
        self.lmbda = 0.0
        self.u = np.zeros(N)

    def rhs(self, u: Array) -> Array:
        assert isinstance(self.laplace, AffineOperator)
        return np.asarray(self.laplace(u) + self.lmbda * np.exp(u))


def test_benchmark_bratu_gelfand_fold_location_and_stability() -> None:
    """Continue 1D Bratu-Gelfand BVP around the classical fold lambda_c ≈ 3.51383 using colored sparse FD."""
    prob = Problem()
    bratu = Bratu1DFDEquation(N=60)
    prob.add_equation(bratu)
    prob.continuation_parameter = (bratu, "lmbda")
    prob.settings.neigs = 6
    prob.continuation_stepper.ds = 0.5
    prob.continuation_stepper.ds_max = 1.0

    # Continue from lambda=0 along lower (stable) branch, around fold, onto upper (unstable) branch
    for _ in range(45):
        prob.continuation_step()
        if float(np.max(prob.u)) > 3.0 and prob.get_continuation_parameter() < 2.5:
            break

    branch = prob.bifurcation_diagram.active_branch
    lmbdas = branch.parameter_vals()
    # Classical analytical fold: lambda_c = 3.513830719...
    assert float(np.max(lmbdas)) == pytest.approx(3.51383, rel=1e-2)
    # Must have folded back onto upper branch (parameter decreases after maximum)
    peak_idx = int(np.argmax(lmbdas))
    assert peak_idx > 0 and peak_idx < len(lmbdas) - 1
    assert lmbdas[-1] < lmbdas[peak_idx] - 0.5
    # Stability must flip from 0 unstable EVs on lower branch to 1 unstable EV on upper branch
    assert branch.solutions[1].nunstable_eigenvalues == 0
    assert branch.solutions[-1].nunstable_eigenvalues == 1


class StuartLandauEquation(Equation):
    """Stuart-Landau Hopf normal form: Hopf at mu=0, limit cycle r=sqrt(mu), T=2*pi/omega."""

    def __init__(self, mu: float = -0.35, omega: float = 2.0) -> None:
        super().__init__(shape=(2,))
        self.mu = mu
        self.omega = omega
        self.u = np.array([0.0, 0.0])

    def rhs(self, u: Array) -> Array:
        x, y = u
        r2 = x * x + y * y
        return np.array([self.mu * x - self.omega * y - x * r2, self.omega * x + self.mu * y - y * r2])

    def jacobian(self, u: Array) -> Matrix:
        x, y = u
        r2 = x * x + y * y
        return np.array(
            [
                [self.mu - r2 - 2 * x * x, -self.omega - 2 * x * y],
                [self.omega - 2 * x * y, self.mu - r2 - 2 * y * y],
            ]
        )


def test_benchmark_stuart_landau_hopf_detection_and_periodic_orbit_continuation() -> None:
    """Detect Hopf at mu=0, then continue the Stuart-Landau limit cycle and verify T, r, and Floquet multipliers."""
    # Part 1: Equilibrium continuation across Hopf at mu = 0
    eq_prob = Problem()
    sl = StuartLandauEquation(mu=-0.35, omega=2.0)
    eq_prob.add_equation(sl)
    eq_prob.continuation_parameter = (sl, "mu")
    eq_prob.settings.neigs = None
    eq_prob.continuation_stepper.ds = 0.1
    eq_prob.continuation_stepper.adapt_stepsize = False

    for _ in range(7):
        eq_prob.continuation_step()

    bifs = eq_prob.bifurcation_diagram.active_branch.bifurcations()
    assert len(bifs) == 1
    assert bifs[0].bifurcation_type() == "HP"
    assert abs(bifs[0].p) <= 0.1

    # Part 2: Periodic orbit continuation in mu using TimePeriodicOrbitHandler
    mu0 = 0.25
    omega = 2.0
    T_exact = 2.0 * np.pi / omega
    Nt = 60

    sl_po = StuartLandauEquation(mu=mu0, omega=omega)
    orbit_handler = TimePeriodicOrbitHandler(sl_po, T=T_exact, Nt=Nt)
    t_norm = orbit_handler.t
    r0 = np.sqrt(mu0)
    orbit0 = np.column_stack([r0 * np.cos(2.0 * np.pi * t_norm), r0 * np.sin(2.0 * np.pi * t_norm)])
    orbit_handler.u = np.append(orbit0.ravel(), T_exact)

    po_prob = Problem()
    po_prob.add_equation(orbit_handler)
    po_prob.continuation_parameter = (sl_po, "mu")
    po_prob.settings.neigs = 0
    po_prob.continuation_stepper.ds = 0.2

    for _ in range(10):
        po_prob.continuation_step()
        mu = po_prob.get_continuation_parameter()
        assert orbit_handler.T == pytest.approx(T_exact, rel=1e-4)
        radii = np.linalg.norm(orbit_handler.u_orbit(), axis=1)
        np.testing.assert_allclose(radii, np.sqrt(mu), rtol=1e-4)

    assert po_prob.get_continuation_parameter() > 0.5
    # Verify final Floquet multipliers match analytical (1, exp(-2 * mu * T))
    mu_final = po_prob.get_continuation_parameter()
    muls = np.sort(np.abs(orbit_handler.floquet_multipliers(use_cache=False)))
    expected_muls = np.sort([1.0, np.exp(-2.0 * mu_final * T_exact)])
    np.testing.assert_allclose(muls, expected_muls, rtol=1e-2, atol=2e-3)


def test_benchmark_2d_allen_cahn_continuation_with_colored_sparse_fd() -> None:
    """Continue 2D Allen-Cahn steady state on [0, pi]^2 with Dirichlet BCs using ContinuationProblem + colored sparse FD."""
    Nx, Ny = 14, 14
    dx = np.pi / (Nx + 1)
    dy = np.pi / (Ny + 1)
    x = np.linspace(dx, np.pi - dx, Nx)
    y = np.linspace(dy, np.pi - dy, Ny)

    # Build 2D homogeneous Dirichlet Laplacian via FiniteDifferencesEquation
    class GridHelper(FiniteDifferencesEquation):
        def rhs(self, u: Array) -> Array:
            return u

    helper = GridHelper(shape=(Ny, Nx))
    helper.x = [x, y]
    helper.bc = DirichletBC((0.0, 0.0))
    helper.build_FD_matrices(approx_order=2)
    assert sp.issparse(helper.laplace)
    L2 = sp.csr_matrix(helper.laplace)

    X, Y = np.meshgrid(x, y)
    u0 = (0.8 * np.sin(X) * np.sin(Y)).ravel()
    rhs_calls = 0

    def allen_cahn_rhs(u: Array, p: ParameterSet) -> Array:
        nonlocal rhs_calls
        rhs_calls += 1
        return np.asarray(L2.dot(u) + p["r"] * u - u**3)

    # First Dirichlet eigenvalue of -Delta on [0, pi]^2 is 2.0, so nontrivial stable branch exists for r > 2.0
    prob = ContinuationProblem(
        F=allen_cahn_rhs,
        u0=u0,
        params=ParameterSet(r=3.5),
        param="r",
        sparsity=L2,
        dFdp=lambda u, p: u,
    )
    prob.settings.neigs = 4
    prob.newton_solver.convergence_tolerance = 1e-9
    prob.newton_solve()
    assert float(np.max(np.abs(prob.rhs(prob.u)))) < 1e-8

    # Colored sparse FD on 14x14 = 196 DOFs uses O(num_colors) RHS calls instead of 197!
    rhs_calls = 0
    J = prob.jacobian(prob.u)
    assert sp.issparse(J)
    assert rhs_calls <= 20

    # Continue downward from r=3.5 toward bifurcation at r=2.0
    prob.continuation_stepper.ds = -0.3
    for _ in range(4):
        prob.continuation_step()
        assert float(np.max(np.abs(prob.rhs(prob.u)))) < 1e-7
        assert prob.bifurcation_diagram.current_solution().is_stable() is True

    assert prob.get_continuation_parameter() < 3.4
    assert prob.norm() > 0.0
