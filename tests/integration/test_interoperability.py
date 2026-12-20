"""Integration tests for bice interoperability with external libraries and parameter containers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest
import scipy.sparse as sp

from bice import ContinuationProblem, ParameterLens
from bice.continuation import (
    compute_hopf_normal_form,
    compute_steady_normal_form,
    continue_fold_curve,
    locate_fold,
    locate_hopf,
    switch_steady_branch,
)
from bice.core.derivatives import JAXDerivativeBackend
from bice.core.types import Array
from bice.demos.interop_scipy_continuation import run_demo


def test_scipy_multiple_shooting_hopf_demo_smoke() -> None:
    """Verify the headless SciPy + MultipleShooting interoperability demo end-to-end."""
    res = run_demo()
    assert abs(res["hopf_mu"]) < 1e-6
    assert res["hopf_omega"] == pytest.approx(1.5, rel=1e-4)
    assert res["first_lyapunov"] < 0.0  # supercritical Hopf
    assert res["po_mu"] > 0.25
    assert res["po_radius"] == pytest.approx(np.sqrt(res["po_mu"]), rel=1e-3)
    assert res["po_period"] == pytest.approx(2.0 * np.pi / 1.5, rel=1e-3)
    # Stable limit cycle: trivial Floquet multiplier ~1 and non-trivial < 1
    mags = np.sort(np.abs(res["floquet_multipliers"]))
    assert mags[-1] == pytest.approx(1.0, abs=1e-2)
    assert mags[0] < 0.9


def test_parameter_containers_and_cusp_fold_curve() -> None:
    """Verify ContinuationProblem works with dict, dataclass, and custom ParameterLens."""

    @dataclass
    class CuspParams:
        a: float
        b: float

    def cusp_rhs(u: Array, p: object) -> Array:
        if isinstance(p, dict):
            a, b = float(p["a"]), float(p["b"])
        else:
            assert isinstance(p, CuspParams)
            a, b = p.a, p.b
        return np.asarray(u**3 + a * u + b, dtype=np.float64)

    # 1. Plain dict parameters: locate fold of u^3 - 3u + b = 0 at u = 1, b = 2
    prob_dict = ContinuationProblem(
        F=cusp_rhs,
        u0=np.array([1.1]),
        params={"a": -3.0, "b": 1.8},
        param="b",
    )
    fold = locate_fold(prob_dict, u0=np.array([1.1]), p0=1.8)
    assert fold.p == pytest.approx(2.0, abs=1e-6)
    assert float(fold.u[0]) == pytest.approx(1.0, abs=1e-6)

    # 2. Dataclass parameters + 2-parameter fold continuation
    prob_dc = ContinuationProblem(
        F=cusp_rhs,
        u0=np.array([1.0]),
        params=CuspParams(a=-3.0, b=2.0),
        param="b",
    )
    lp = locate_fold(prob_dc, u0=np.array([1.0]), p0=2.0)
    branch = continue_fold_curve(prob_dc, lp=lp, param1="b", param2="a", ds=0.2, max_steps=5)
    assert len(branch.points) >= 5
    # Verify exact analytical fold curve b^2 = -4/27 * a^3
    for pt in branch.points:
        assert pt.p1**2 == pytest.approx(-4.0 / 27.0 * pt.p2**3, rel=1e-3, abs=1e-4)

    # 3. Custom ParameterLens for pitchfork normal form + branch switch
    state = {"nested": {"r": 0.5}}

    class NestedRLens(ParameterLens):
        def get(self, params: dict[str, dict[str, float]]) -> float:
            return float(params["nested"]["r"])

        def set(self, params: dict[str, dict[str, float]], value: float) -> dict[str, dict[str, float]]:
            return {"nested": {"r": float(value)}}

    prob_lens = ContinuationProblem(
        F=lambda u, p: p["nested"]["r"] * u - u**3,
        u0=np.array([0.0]),
        params=state,
        param=NestedRLens("nested.r"),
    )
    from bice.continuation import locate_branch_point

    bp = locate_branch_point(prob_lens, u0=np.array([0.0]), p0=0.2)
    assert bp.p == pytest.approx(0.0, abs=1e-6)
    nf = compute_steady_normal_form(prob_lens, bp)
    assert nf.kind == "supercritical_pitchfork"
    guess = switch_steady_branch(prob_lens, nf, amplitude=0.2)
    prob_lens.set_continuation_parameter(guess.p)
    prob_lens.u = guess.u
    prob_lens.newton_solve()
    assert abs(float(prob_lens.u[0])) == pytest.approx(np.sqrt(max(prob_lens.get_continuation_parameter(), 0.0)), rel=1e-4)


def test_external_sparse_brusselator_pde_hopf_and_normal_form() -> None:
    """Verify ContinuationProblem + external scipy.sparse Laplacian locates a 1D PDE Hopf point."""
    N = 16
    L_domain = 1.0
    dx = L_domain / (N + 1)
    main = -2.0 * np.ones(N)
    off = np.ones(N - 1)
    L1d = sp.diags([off, main, off], offsets=[-1, 0, 1], format="csr") / (dx * dx)
    # Block-diagonal sparsity for (u, v) interleaved or stacked [u; v]
    sparsity = sp.bmat([[L1d, sp.eye(N)], [sp.eye(N), L1d]], format="csr")

    Du, Dv = 0.01, 0.02
    a = 2.0

    def brusselator_1d(w: Array, p: dict[str, float]) -> Array:
        u = w[:N]
        v = w[N:]
        b = p["b"]
        # Homogeneous Dirichlet-like offset: steady state u=a, v=b/a at interior with Neumann-like boundary
        du = Du * L1d.dot(u - a) + a - (b + 1.0) * u + u**2 * v
        dv = Dv * L1d.dot(v - b / a) + b * u - u**2 * v
        return np.concatenate([du, dv])

    b0 = 4.5
    u0 = np.concatenate([np.full(N, a), np.full(N, b0 / a)])
    prob = ContinuationProblem(
        F=brusselator_1d,
        u0=u0,
        params={"b": b0},
        param="b",
        sparsity=sparsity,
    )
    # Homogeneous Hopf threshold in 1D Brusselator is near b = 1 + a^2 = 5.0 (plus small diffusion shift)
    hopf = locate_hopf(prob, u0=u0, p0=4.8)
    assert 4.9 < hopf.p < 5.5
    assert hopf.omega > 1.0
    nf = compute_hopf_normal_form(prob, hopf)
    assert np.isfinite(nf.l1)


def test_jax_backend_interoperability() -> None:
    """Verify JAXDerivativeBackend integrates with ContinuationProblem when JAX is installed."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    jax.config.update("jax_enable_x64", True)

    def f_jax(u: Array, p: float) -> Array:
        return jnp.asarray([p * u[0] - u[0] ** 3 + u[1], -u[1] + 0.5 * u[0] ** 2])

    backend = JAXDerivativeBackend(f_jax)
    u_test = np.array([1.2, 0.4])
    J = backend.jacobian(u_test, 2.0)
    expected_J = np.array([[2.0 - 3.0 * 1.2**2, 1.0], [1.2, -1.0]])
    np.testing.assert_allclose(J, expected_J, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(backend.df_dp(u_test, 2.0), [1.2, 0.0], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(backend.jvp(u_test, 2.0, np.array([1.0, -2.0])), expected_J @ np.array([1.0, -2.0]), rtol=1e-10)
