"""Unit tests for Cayley/multi-shift EigenSolver, LP/BP/HP classification, and minimally augmented codim-1 localization."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from bice import ContinuationProblem, ParameterSet
from bice.continuation.codim1 import (
    locate_branch_point,
    locate_fold,
    locate_hopf,
    solve_2bordered,
    solve_complex_bordered,
)
from bice.core.solvers import EigenSolver
from bice.core.types import Array, Matrix
from bice.pde.finite_differences import AffineOperator, DirichletBC, FiniteDifferencesEquation


def test_cayley_eigensolver_captures_high_frequency_hopf_and_filters_dae() -> None:
    """Verify Cayley transform finds high-frequency Hopf eigenvalues missed by sigma=0 shift-invert and filters DAE infs."""
    # 50 stable real eigenvalues near -0.2 .. -5.0, PLUS a high-frequency unstable Hopf pair at +0.05 +- 25i
    n_real = 50
    real_eigs = np.linspace(-0.2, -5.0, n_real)
    blocks = [
        sp.diags(real_eigs, format="csc"),
        sp.csc_matrix([[0.05, -25.0], [25.0, 0.05]]),
        sp.csc_matrix([[-1.0]]),  # algebraic DAE constraint row (M = 0)
    ]
    A = sp.block_diag(blocks, format="csc")
    M = sp.diags(np.concatenate([np.ones(n_real + 2), [0.0]]), format="csc")

    # Standard shift-invert at sigma = 0 with k = 6 misses the high-frequency Hopf pair at +-25i!
    es_si = EigenSolver()
    es_si.method = "shift_invert"
    es_si.shift = 0.0
    ev_si, _ = es_si.solve(A, M, k=6)
    assert np.max(ev_si.real) < 0.0  # missed +0.05 +- 25i

    # Cayley transform maps entire right half-plane outside unit circle -> finds +0.05 +- 25i immediately!
    es_cayley = EigenSolver()
    es_cayley.method = "cayley"
    es_cayley.cayley_sigma = 10.0
    es_cayley.cayley_mu = -10.0
    ev_c, vec_c = es_cayley.solve(A, M, k=6)
    assert ev_c.size >= 2
    assert ev_c[0].real == pytest.approx(0.05, abs=1e-8)
    assert abs(ev_c[0].imag) == pytest.approx(25.0, abs=1e-8)
    assert ev_c[1].real == pytest.approx(0.05, abs=1e-8)
    # Verify eigenvector residual A v = lambda M v
    res = A.dot(vec_c[0]) - ev_c[0] * M.dot(vec_c[0])
    assert float(np.linalg.norm(res)) < 1e-8

    # Multi-shift also finds both real modes near 0 and Hopf pair near 25i
    es_ms = EigenSolver()
    es_ms.method = "multi_shift"
    es_ms.shifts = [0.0, 25.0j]
    ev_ms, _ = es_ms.solve(A, M, k=4)
    assert ev_ms[0].real == pytest.approx(0.05, abs=1e-8)
    assert abs(ev_ms[0].imag) == pytest.approx(25.0, abs=1e-8)


def test_codim1_automatic_lp_vs_bp_vs_hp_classification() -> None:
    """Verify Solution.bifurcation_type() distinguishes LP (Fold), BP (Branch Point), and HP (Hopf)."""
    # 1. Fold (LP): 0 = p - u^2
    fold_prob = ContinuationProblem(
        F=lambda u, p: p - u**2,
        u0=np.array([0.5]),
        params=0.25,
        J=lambda u, p: np.array([[-2.0 * u[0]]]),
        dFdp=lambda u, p: np.ones_like(u),
    )
    fold_prob.settings.neigs = None
    fold_prob.continuation_stepper.ds = -0.15
    fold_prob.continuation_stepper.adapt_stepsize = False
    for _ in range(12):
        fold_prob.continuation_step()
    fold_bifs = fold_prob.bifurcation_diagram.active_branch.bifurcations()
    assert len(fold_bifs) >= 1
    assert any(b.bifurcation_type() == "LP" for b in fold_bifs)

    # 2. Branch Point (BP): 0 = r * u - u^3 along trivial branch u = 0
    bp_prob = ContinuationProblem(
        F=lambda u, r: r * u - u**3,
        u0=np.array([0.0]),
        params=-0.25,
        J=lambda u, r: np.array([[r - 3.0 * u[0] ** 2]]),
        dFdp=lambda u, r: u,
    )
    bp_prob.settings.neigs = None
    bp_prob.continuation_stepper.ds = 0.1
    bp_prob.continuation_stepper.adapt_stepsize = False
    for _ in range(6):
        bp_prob.continuation_step()
    bp_bifs = bp_prob.bifurcation_diagram.active_branch.bifurcations()
    assert len(bp_bifs) == 1
    assert bp_bifs[0].bifurcation_type() == "BP"

    # 3. Hopf (HP): Brusselator at b = 1 + a^2 = 2.0 (a = 1.0)
    def bruss(u: Array, b: float) -> Array:
        x, y = u
        a = 1.0
        return np.array([a - (b + 1.0) * x + x * x * y, b * x - x * x * y])

    hp_prob = ContinuationProblem(F=bruss, u0=np.array([1.0, 1.75]), params=1.75)
    hp_prob.settings.neigs = None
    hp_prob.continuation_stepper.ds = 0.1
    hp_prob.continuation_stepper.adapt_stepsize = False
    for _ in range(6):
        hp_prob.continuation_step()
    hp_bifs = hp_prob.bifurcation_diagram.active_branch.bifurcations()
    assert len(hp_bifs) == 1
    assert hp_bifs[0].bifurcation_type() == "HP"


def test_locate_fold_scalar_and_bratu_sparse_pde() -> None:
    """Verify minimally augmented locate_fold converges quadratically on scalar and sparse 1D Bratu PDE."""
    # 1. Scalar fold: 0 = p - u^2 -> exact (u=0, p=0)
    prob = ContinuationProblem(
        F=lambda u, p: p - u**2,
        u0=np.array([0.4]),
        params=0.2,
        J=lambda u, p: np.array([[-2.0 * u[0]]]),
        dFdp=lambda u, p: np.ones_like(u),
    )
    lp = locate_fold(prob, tol=1e-11)
    assert lp.converged
    assert lp.kind == "LP"
    assert lp.niterations <= 8
    assert lp.p == pytest.approx(0.0, abs=1e-11)
    np.testing.assert_allclose(lp.u, [0.0], atol=1e-11)

    # 2. Sparse 1D Bratu-Gelfand BVP (N = 50): u'' + lambda * exp(u) = 0 -> fold at lambda_c ≈ 3.51383
    N = 50
    dx = 1.0 / (N + 1)
    x = np.linspace(dx, 1.0 - dx, N)

    class BratuHelper(FiniteDifferencesEquation):
        def rhs(self, u: Array) -> Array:
            return u

    helper = BratuHelper(shape=(N,))
    helper.x = [x]
    helper.bc = DirichletBC((0.0, 0.0))
    helper.build_FD_matrices(approx_order=2)
    assert isinstance(helper.laplace, AffineOperator)
    L = sp.csr_matrix(helper.laplace.Q)

    bratu = ContinuationProblem(
        F=lambda u, lam: np.asarray(L.dot(u) + lam * np.exp(u)),
        u0=1.1 * np.sin(np.pi * x),
        params=3.45,
        J=lambda u, lam: L + sp.diags(lam * np.exp(u), format="csr"),
        dFdp=lambda u, lam: np.exp(u),
    )
    lp_bratu = locate_fold(bratu, tol=1e-10)
    assert lp_bratu.converged
    assert lp_bratu.p == pytest.approx(3.51383, rel=1e-3)
    assert lp_bratu.residual_norm < 1e-10
    # Verify exact nullvector J v = 0 and w^T J = 0
    J_star = bratu.eval_jacobian(lp_bratu.u, lp_bratu.p)
    assert float(np.linalg.norm(J_star.dot(lp_bratu.v))) < 1e-10
    assert float(np.linalg.norm(J_star.T.dot(lp_bratu.w))) < 1e-10


def test_locate_branch_point_pitchfork_transcritical_and_2d() -> None:
    """Verify Griewank-Reddien locate_branch_point converges quadratically on pitchfork, transcritical, and 2D BP."""
    # 1. Supercritical pitchfork: 0 = r * u - u^3 -> exact BP at (u=0, r=0)
    pf = ContinuationProblem(
        F=lambda u, r: r * u - u**3,
        u0=np.array([0.25]),
        params=0.2,
        J=lambda u, r: np.array([[r - 3.0 * u[0] ** 2]]),
        dFdp=lambda u, r: u,
    )
    bp = locate_branch_point(pf, tol=1e-11)
    assert bp.converged
    assert bp.kind == "BP"
    assert bp.p == pytest.approx(0.0, abs=1e-11)
    np.testing.assert_allclose(bp.u, [0.0], atol=1e-11)

    # 2. Transcritical: 0 = r * u - u^2 -> exact BP at (u=0, r=0)
    tc = ContinuationProblem(
        F=lambda u, r: r * u - u**2,
        u0=np.array([0.15]),
        params=0.1,
        J=lambda u, r: np.array([[r - 2.0 * u[0]]]),
        dFdp=lambda u, r: u,
    )
    bp_tc = locate_branch_point(tc, tol=1e-11)
    assert bp_tc.converged
    assert bp_tc.p == pytest.approx(0.0, abs=1e-11)
    np.testing.assert_allclose(bp_tc.u, [0.0], atol=1e-11)

    # 3. 2D coupled pitchfork: u1' = r*u1 - u1^3 + u1*u2, u2' = -u2 + u1^2 -> exact BP at (0, 0, r=0)
    def f2(u: Array, r: float) -> Array:
        return np.array([r * u[0] - u[0] ** 3 + u[0] * u[1], -u[1] + u[0] ** 2])

    def j2(u: Array, r: float) -> Matrix:
        return np.array([[r - 3.0 * u[0] ** 2 + u[1], u[0]], [2.0 * u[0], -1.0]])

    p2 = ContinuationProblem(F=f2, u0=np.array([0.15, 0.02]), params=0.15, J=j2, dFdp=lambda u, r: np.array([u[0], 0.0]))
    bp2 = locate_branch_point(p2, tol=1e-10)
    assert bp2.converged
    assert bp2.p == pytest.approx(0.0, abs=1e-10)
    np.testing.assert_allclose(bp2.u, [0.0, 0.0], atol=1e-10)
    np.testing.assert_allclose(np.abs(bp2.v), [1.0, 0.0], atol=1e-10)


def test_locate_hopf_brusselator_and_generalized_mass_matrix() -> None:
    """Verify minimally augmented locate_hopf hits exact Brusselator Hopf (b = 1 + a^2, omega = a) and supports M != I."""
    a = 1.2

    def bruss_rhs(u: Array, p: ParameterSet) -> Array:
        x, y = u
        b = p["b"]
        return np.array([a - (b + 1.0) * x + x * x * y, b * x - x * x * y])

    def bruss_jac(u: Array, p: ParameterSet) -> Matrix:
        x, y = u
        b = p["b"]
        return np.array([[-(b + 1.0) + 2.0 * x * y, x * x], [b - 2.0 * x * y, -x * x]])

    prob = ContinuationProblem(
        F=bruss_rhs,
        u0=np.array([a, 2.0 / a]),
        params=ParameterSet(b=2.0),
        param="b",
        J=bruss_jac,
        dFdp=lambda u, p: np.array([-u[0], u[0]]),
    )
    hp = locate_hopf(prob, omega0=1.0, tol=1e-11)
    assert hp.converged
    assert hp.kind == "HP"
    assert hp.p == pytest.approx(1.0 + a**2, abs=1e-11)
    assert hp.omega == pytest.approx(a, abs=1e-11)
    np.testing.assert_allclose(hp.u, [a, (1.0 + a**2) / a], atol=1e-11)
    # Verify exact complex eigenvector J v = i * omega * v and normalization w^H v = 1
    J_star = prob.eval_jacobian(hp.u, prob.params.with_updated(b=hp.p))
    assert float(np.linalg.norm(J_star.dot(hp.v) - 1j * hp.omega * hp.v)) < 1e-11
    assert complex(np.vdot(hp.w, hp.v)) == pytest.approx(1.0 + 0.0j, abs=1e-11)

    # Non-identity mass matrix M = diag(2, 0.5) on Stuart-Landau:
    # M du/dt = [[mu, -omega], [omega, mu]] u - |u|^2 u
    # Generalized eigenvalues at u=0: det([[mu - 2*lam, -omega], [omega, mu - 0.5*lam]]) = 0
    # => lam^2 - (2.5*mu)*lam + (mu^2 + omega^2) = 0 => Hopf at mu = 0, omega_eff = omega (since 2*0.5 = 1)!
    M_diag = sp.diags([2.0, 0.5], format="csr")
    omega_true = 3.0
    sl_m = ContinuationProblem(
        F=lambda u, mu: np.array(
            [
                mu * u[0] - omega_true * u[1] - u[0] * (u[0] ** 2 + u[1] ** 2),
                omega_true * u[0] + mu * u[1] - u[1] * (u[0] ** 2 + u[1] ** 2),
            ]
        ),
        u0=np.array([0.0, 0.0]),
        params=-0.3,
        M=M_diag,
    )
    hp_m = locate_hopf(sl_m, omega0=2.5, tol=1e-10)
    assert hp_m.converged
    assert hp_m.p == pytest.approx(0.0, abs=1e-10)
    assert hp_m.omega == pytest.approx(omega_true, abs=1e-10)
    assert complex(np.vdot(hp_m.w, M_diag.dot(hp_m.v))) == pytest.approx(1.0 + 0.0j, abs=1e-10)


def test_bordered_helper_solvers_singular_fallback() -> None:
    """Verify solve_2bordered and solve_complex_bordered handle singular core matrices cleanly."""
    # Singular J with nonsingular (N+2)x(N+2) bordered matrix
    J = np.array([[0.0, 0.0], [0.0, -2.0]])
    B = np.array([[1.0, 0.0], [0.0, 1.0]])
    C = np.array([[1.0, 0.0], [0.0, 1.0]])
    D = np.array([[0.0, 1.0], [1.0, 0.0]])
    f = np.array([3.0, -4.0])
    g = np.array([1.0, 2.0])
    x, y = solve_2bordered(J, B, C, D, f, g)
    np.testing.assert_allclose(J @ x + B @ y, f, atol=1e-12)
    np.testing.assert_allclose(C @ x + D @ y, g, atol=1e-12)

    # Complex singular A with nonsingular (N+1)x(N+1) bordered matrix
    A = np.array([[0.0 + 0.0j, 1.0j], [0.0, 2.0 - 1.0j]])
    b = np.array([1.0 + 0.0j, 0.0 + 0.0j])
    c = np.array([1.0 + 0.0j, 0.0 + 0.0j])
    xc, yc = solve_complex_bordered(A, b, c, 0.0, np.array([2.0 + 1.0j, 3.0]), 1.0 + 0.5j)
    np.testing.assert_allclose(A @ xc + b * yc, np.array([2.0 + 1.0j, 3.0]), atol=1e-12)
    assert complex(np.vdot(c, xc)) == pytest.approx(1.0 + 0.5j, abs=1e-12)
