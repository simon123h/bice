"""Unit tests for Gauss-Legendre orthogonal collocation, adaptive meshes, and Periodic QR Floquet multipliers."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.integrate
import scipy.sparse as sp

from bice import ParameterSet
from bice.continuation.collocation import (
    OrthogonalCollocationProblem,
    gauss_legendre_collocation_matrices,
    periodic_qr_floquet_multipliers,
)
from bice.core.derivatives import dense_fd_jacobian
from bice.core.types import Array, Matrix


def _stuart_landau_rhs(u: Array, p: ParameterSet) -> Array:
    x, y = u
    r2 = x * x + y * y
    mu, w = p["mu"], p["w"]
    return np.array([mu * x - w * y - x * r2, w * x + mu * y - y * r2])


def _stuart_landau_jac(u: Array, p: ParameterSet) -> Matrix:
    x, y = u
    r2 = x * x + y * y
    mu, w = p["mu"], p["w"]
    return np.array([[mu - r2 - 2 * x * x, -w - 2 * x * y], [w - 2 * x * y, mu - r2 - 2 * y * y]])


def test_gauss_legendre_matrices_exact_for_degree_m_polynomials() -> None:
    """Verify Lagrange L and D matrices are exact for polynomials up to degree m."""
    for m in (2, 3, 4, 5):
        xi, zeta, weights, L, D = gauss_legendre_collocation_matrices(m)
        assert np.sum(weights) == pytest.approx(1.0, abs=1e-14)
        for deg in range(m + 1):
            poly_xi = xi**deg
            poly_zeta = zeta**deg
            dpoly_zeta = deg * (zeta ** (deg - 1)) if deg > 0 else np.zeros_like(zeta)
            np.testing.assert_allclose(L @ poly_xi, poly_zeta, atol=1e-13)
            np.testing.assert_allclose(D @ poly_xi, dpoly_zeta, atol=1e-12)


def test_collocation_jacobian_and_stuart_landau_superconvergence() -> None:
    """Verify sparse ABD Jacobian, 8th-order accuracy on Stuart-Landau with ntst=10, and continuation."""
    params = ParameterSet(mu=0.5, w=2.0)
    T_exact = 2.0 * np.pi / params["w"]

    coll = OrthogonalCollocationProblem(
        F=_stuart_landau_rhs,
        N=2,
        params=params,
        param="mu",
        ntst=10,
        m=4,
        J=_stuart_landau_jac,
        dFdp=lambda u, p: u,
    )

    # Perturbed initial guess (slightly wrong amplitude and period)
    U0 = coll.pack_orbit(lambda tau: np.array([0.85 * np.cos(2 * np.pi * tau), 0.85 * np.sin(2 * np.pi * tau)]), T=T_exact * 1.05)

    # 1. Exact sparse ABD Jacobian matches central FD
    J_ana = coll.jacobian(U0)
    assert sp.issparse(J_ana)
    J_fd = dense_fd_jacobian(coll.rhs, U0, method="central")
    np.testing.assert_allclose(J_ana.toarray(), J_fd, rtol=1e-7, atol=1e-7)

    # 2. Newton solve converges to machine-precision orbit (order 8 with only 10 intervals!)
    prob = coll.to_continuation_problem(U0)
    prob.newton_solver.convergence_tolerance = 1e-11
    prob.newton_solve()
    sol = coll.unpack_orbit(prob.u)
    assert sol.T == pytest.approx(T_exact, abs=1e-8)

    # 3. Floquet multipliers match exact (1.0, exp(-2 * mu * T)) to < 1e-7!
    muls = coll.floquet_multipliers(prob.u, prob.params)
    expected = np.sort([1.0, np.exp(-2.0 * params["mu"] * T_exact)])[::-1]
    np.testing.assert_allclose(np.abs(muls), expected, rtol=1e-7, atol=1e-7)

    # 4. Matrix-free monodromy_operator matches product of interval propagators
    op = coll.monodromy_operator(prob.u, prob.params)
    props = coll.interval_propagators(prob.u, prob.params)
    Phi = np.eye(2)
    for P in props:
        Phi = P @ Phi
    v = np.array([0.6, -0.8])
    np.testing.assert_allclose(op.matvec(v), Phi @ v, rtol=1e-12, atol=1e-12)

    # 5. Pseudo-arclength continuation in mu
    prob.continuation_stepper.ds = 0.3
    for _ in range(5):
        prob.continuation_step()
        coll.update_phase_reference(prob.u)
        mu_cur = prob.get_continuation_parameter()
        s_cur = coll.unpack_orbit(prob.u)
        assert s_cur.T == pytest.approx(T_exact, abs=1e-7)
        radii = np.linalg.norm(s_cur.u_mesh.reshape((-1, 2)), axis=1)
        np.testing.assert_allclose(radii, np.sqrt(mu_cur), rtol=1e-6)


def test_collocation_complex_floquet_and_stiff_periodic_qr() -> None:
    """Verify complex Neimark-Sacker multipliers and overflow-free Periodic QR on extreme stiffness."""
    mu, omega, gamma, nu = 0.5, 2.0, 0.3, 1.3
    T_exact = 2.0 * np.pi / omega

    def f4(u: Array, p: float) -> Array:
        x, y, z, w = u
        r2 = x * x + y * y
        return np.array([p * x - omega * y - x * r2, omega * x + p * y - y * r2, -gamma * z - nu * w, nu * z - gamma * w])

    coll = OrthogonalCollocationProblem(F=f4, N=4, params=mu, ntst=12, m=4)
    r = np.sqrt(mu)
    U = coll.pack_orbit(
        lambda tau: np.array([r * np.cos(2 * np.pi * tau), r * np.sin(2 * np.pi * tau), 0.0, 0.0]),
        T=T_exact,
    )
    prob = coll.to_continuation_problem(U)
    prob.newton_solver.convergence_tolerance = 1e-11
    prob.newton_solve()

    muls = coll.floquet_multipliers(prob.u, prob.params)
    expected = np.array(
        [
            1.0 + 0.0j,
            np.exp(-2.0 * mu * T_exact) + 0.0j,
            np.exp((-gamma + 1j * nu) * T_exact),
            np.exp((-gamma - 1j * nu) * T_exact),
        ]
    )
    got_s = muls[np.lexsort((muls.imag, muls.real))]
    exp_s = expected[np.lexsort((expected.imag, expected.real))]
    np.testing.assert_allclose(got_s, exp_s, rtol=1e-6, atol=1e-6)

    # Extreme stiffness: 200 propagators with eigenvalues e^+2 and e^-3 (product e^+400 / e^-600 overflows float64!).
    # Periodic QR in log-space must stay finite and preserve the leading multiplier sign/order without NaN.
    rot = np.array([[np.cos(0.1), -np.sin(0.1)], [np.sin(0.1), np.cos(0.1)]])
    D = np.diag([np.exp(2.0), np.exp(-3.0)])
    props_stiff = [rot @ D @ rot.T for _ in range(200)]
    stiff_muls = periodic_qr_floquet_multipliers(props_stiff)
    assert np.all(np.isfinite(stiff_muls))
    assert abs(stiff_muls[0]) > 1e100
    assert abs(stiff_muls[1]) < 1e-100


def test_collocation_van_der_pol_adaptive_mesh() -> None:
    """Verify adapt_mesh() concentrates intervals in sharp transition layers of Van der Pol (mu=4.0)."""
    mu = 4.0

    def vdp(u: Array, p: float) -> Array:
        x, y = u
        return np.array([y, p * (1.0 - x * x) * y - x])

    def vdp_jac(u: Array, p: float) -> Matrix:
        x, y = u
        return np.array([[0.0, 1.0], [-2.0 * p * x * y - 1.0, p * (1.0 - x * x)]])

    # Generate initial approximate limit cycle via brief SciPy integration
    sol_ivp = scipy.integrate.solve_ivp(lambda t, y: vdp(y, mu), (0.0, 40.0), [2.0, 0.0], method="Radau", rtol=1e-8, atol=1e-10)
    # Find last two upward zero crossings of x to estimate one full period
    sol_period = scipy.integrate.solve_ivp(
        lambda t, y: vdp(y, mu),
        (0.0, 15.0),
        sol_ivp.y[:, -1],
        method="Radau",
        dense_output=True,
        rtol=1e-9,
        atol=1e-11,
        events=lambda t, y: y[0],
    )
    # Use two consecutive crossings separated by one full period (every 2nd zero crossing)
    crossings = sol_period.t_events[0]
    t0, t1 = float(crossings[0]), float(crossings[2])
    T_guess = t1 - t0

    coll = OrthogonalCollocationProblem(F=vdp, N=2, params=mu, ntst=32, m=4, J=vdp_jac)
    U0 = coll.pack_orbit(lambda tau: np.asarray(sol_period.sol(t0 + tau * T_guess)), T=T_guess)

    prob = coll.to_continuation_problem(U0)
    prob.newton_solver.convergence_tolerance = 1e-10
    prob.newton_solve()

    # Adapt mesh to the sharp relaxation oscillation
    U_adapted = coll.adapt_mesh(prob.u)
    h_adapted = coll.h
    # Mesh must become genuinely non-uniform (concentrated in the fast jumps!)
    assert float(np.max(h_adapted) / np.min(h_adapted)) > 2.5

    # Re-solve on adapted mesh and verify period (~10.2035) and trivial multiplier = 1.0
    prob_a = coll.to_continuation_problem(U_adapted)
    prob_a.newton_solver.convergence_tolerance = 1e-10
    prob_a.newton_solve()
    sol_a = coll.unpack_orbit(prob_a.u)
    assert sol_a.T == pytest.approx(10.2035, rel=1e-3)

    muls = coll.floquet_multipliers(prob_a.u, prob_a.params)
    # Van der Pol limit cycle is strongly attracting: trivial multiplier = 1.0, second multiplier << 1
    assert abs(muls[0] - 1.0) < 1e-4
    assert abs(muls[1]) < 1e-2
