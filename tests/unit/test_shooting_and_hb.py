"""Unit tests for pluggable MultipleShootingProblem (TimeIntegratorProtocol) and HarmonicBalanceProblem."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from bice import ParameterSet
from bice.continuation.shooting import (
    HarmonicBalanceProblem,
    MultipleShootingProblem,
    ScipyIntegrator,
    TimeIntegratorProtocol,
    fourier_diff_matrix,
)
from bice.core.derivatives import dense_fd_jacobian
from bice.core.types import Array, Matrix


def _stuart_landau(u: Array, p: ParameterSet) -> Array:
    x, y = u
    r2 = x * x + y * y
    return np.array([p["mu"] * x - p["w"] * y - x * r2, p["w"] * x + p["mu"] * y - y * r2])


def test_multiple_shooting_scipy_and_custom_pluggable_integrator() -> None:
    """Verify MultipleShootingProblem (single & multi-section), matrix-free monodromy, and custom integrator."""
    params = ParameterSet(mu=0.5, w=2.0)
    T_exact = 2.0 * np.pi / params["w"]

    scipy_int = ScipyIntegrator(method="DOP853", rtol=1e-10, atol=1e-12)
    assert isinstance(scipy_int, TimeIntegratorProtocol)

    # 1. Multiple shooting (M = 4 sections) on Stuart-Landau
    ms = MultipleShootingProblem(F=_stuart_landau, N=2, params=params, param="mu", M=4, integrator=scipy_int)
    U0 = ms.pack_sections(np.array([0.85, 0.0]), T=T_exact * 1.05)

    # Verify sparse Jacobian matches central FD
    J_ana = ms.jacobian(U0)
    J_fd = dense_fd_jacobian(ms.rhs, U0, method="central", eps=1e-6)
    np.testing.assert_allclose(J_ana.toarray(), J_fd, rtol=1e-4, atol=1e-4)

    # Newton solve and continuation
    prob = ms.to_continuation_problem(U0)
    prob.newton_solver.convergence_tolerance = 1e-9
    prob.newton_solve()
    secs, T_sol = ms.unpack_sections(prob.u)
    assert T_sol == pytest.approx(T_exact, abs=1e-7)
    np.testing.assert_allclose(np.linalg.norm(secs, axis=1), np.sqrt(params["mu"]), rtol=1e-7)

    # Exact Floquet multipliers and matrix-free monodromy operator
    muls = ms.floquet_multipliers(prob.u, prob.params)
    expected = np.sort([1.0, np.exp(-2.0 * params["mu"] * T_exact)])[::-1]
    np.testing.assert_allclose(np.abs(muls), expected, rtol=1e-5, atol=1e-5)

    mon_op = ms.monodromy_operator(prob.u, prob.params)
    v = np.array([0.5, -0.5])
    props = ms.section_propagators(prob.u, prob.params)
    Phi = np.eye(2)
    for P in props:
        Phi = P @ Phi
    np.testing.assert_allclose(mon_op.matvec(v), Phi @ v, rtol=1e-4, atol=1e-4)

    # Pseudo-arclength continuation in mu
    prob.continuation_stepper.ds = 0.2
    for _ in range(3):
        prob.continuation_step()
        ms.update_phase_reference(prob.u, prob.params)
        s_cur, T_cur = ms.unpack_sections(prob.u)
        assert T_cur == pytest.approx(T_exact, abs=1e-6)
        np.testing.assert_allclose(np.linalg.norm(s_cur, axis=1), np.sqrt(prob.get_continuation_parameter()), rtol=1e-6)

    # 2. Custom pluggable RK4 integrator (verifying ADR 006 library-agnostic TimeIntegratorProtocol)
    class CustomRK4Integrator:
        def __init__(self, nsteps: int = 80) -> None:
            self.nsteps = nsteps

        def integrate(
            self,
            rhs: Callable[[float, Array], Array],
            u0: Array,
            t_span: tuple[float, float],
            jac: Callable[[float, Array], Matrix] | None = None,
        ) -> Array:
            t0, t1 = t_span
            h = (t1 - t0) / self.nsteps
            y = np.asarray(u0, dtype=np.float64).copy()
            t = t0
            for _ in range(self.nsteps):
                k1 = rhs(t, y)
                k2 = rhs(t + 0.5 * h, y + 0.5 * h * k1)
                k3 = rhs(t + 0.5 * h, y + 0.5 * h * k2)
                k4 = rhs(t + h, y + h * k3)
                y = y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
                t += h
            return y

    custom_int = CustomRK4Integrator(nsteps=80)
    assert isinstance(custom_int, TimeIntegratorProtocol)
    ms_single = MultipleShootingProblem(F=_stuart_landau, N=2, params=params, param="mu", M=1, integrator=custom_int)
    U_single = ms_single.pack_sections(np.array([0.8, 0.0]), T=T_exact * 1.03)
    prob_s = ms_single.to_continuation_problem(U_single)
    prob_s.newton_solver.convergence_tolerance = 1e-8
    prob_s.newton_solve()
    _, T_single = ms_single.unpack_sections(prob_s.u)
    assert T_single == pytest.approx(T_exact, abs=1e-5)


def test_harmonic_balance_spectral_accuracy_and_continuation() -> None:
    """Verify Fourier spectral differentiation, HarmonicBalanceProblem accuracy, and continuation on Brusselator."""
    # Exact spectral differentiation of sin(2*pi*k*t)
    Nt = 17
    D = fourier_diff_matrix(Nt)
    t = np.linspace(0.0, 1.0, Nt, endpoint=False)
    for k in range(1, 8):
        np.testing.assert_allclose(D @ np.sin(2 * np.pi * k * t), 2 * np.pi * k * np.cos(2 * np.pi * k * t), atol=1e-11)

    # Stuart-Landau is a pure single harmonic -> HarmonicBalance with K=3 hits machine precision!
    params = ParameterSet(mu=0.5, w=2.0)
    T_exact = 2.0 * np.pi / params["w"]
    hb = HarmonicBalanceProblem(F=_stuart_landau, N=2, params=params, param="mu", n_harmonics=3)
    U0 = hb.pack_orbit(lambda tau: np.array([0.8 * np.cos(2 * np.pi * tau), 0.8 * np.sin(2 * np.pi * tau)]), T=T_exact * 1.05)

    # Exact Jacobian check
    J_ana = hb.jacobian(U0)
    J_fd = dense_fd_jacobian(hb.rhs, U0, method="central")
    np.testing.assert_allclose(J_ana.toarray(), J_fd, rtol=1e-6, atol=1e-6)

    prob = hb.to_continuation_problem(U0)
    prob.newton_solver.convergence_tolerance = 1e-11
    prob.newton_solve()
    samples, T_sol = hb.unpack_orbit(prob.u)
    assert T_sol == pytest.approx(T_exact, abs=1e-11)
    np.testing.assert_allclose(np.linalg.norm(samples, axis=1), np.sqrt(params["mu"]), atol=1e-11)

    # Fourier spectrum must concentrate exclusively in k=1 harmonic
    coeffs = hb.fourier_coefficients(prob.u)
    assert float(np.linalg.norm(coeffs[0])) < 1e-11
    assert float(np.linalg.norm(coeffs[1])) > 0.4
    assert float(np.linalg.norm(coeffs[2:])) < 1e-11

    # Continuation in mu
    prob.continuation_stepper.ds = 0.25
    for _ in range(3):
        prob.continuation_step()
        hb.update_phase_reference(prob.u)
        s_cur, T_cur = hb.unpack_orbit(prob.u)
        assert T_cur == pytest.approx(T_exact, abs=1e-10)
        np.testing.assert_allclose(np.linalg.norm(s_cur, axis=1), np.sqrt(prob.get_continuation_parameter()), atol=1e-9)

    # Floquet multipliers
    muls = hb.floquet_multipliers(prob.u, prob.params)
    assert abs(muls[0] - 1.0) < 0.05
    assert abs(muls[1]) < 0.5
