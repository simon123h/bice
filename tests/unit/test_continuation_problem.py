"""Unit tests for ContinuationProblemProtocol, ContinuationProblem, and ParameterSet/ParameterLens."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import scipy.sparse as sp

from bice import (
    ContinuationProblem,
    ContinuationProblemProtocol,
    Equation,
    ParameterSet,
    Problem,
)
from bice.core.continuation_problem import AttributeParameterLens, MappingParameterLens, ScalarParameterLens
from bice.core.derivatives import dense_fd_jacobian, directional_jvp
from bice.core.types import Array


def _make_fake_jax() -> tuple[Any, Any]:
    """Minimal NumPy-backed JAX shim for testing from_jax without requiring jax installed."""

    def jit(fn: Callable[..., Any]) -> Callable[..., Any]:
        return fn

    def jvp(fn: Callable[[Any], Any], primals: tuple[Any, ...], tangents: tuple[Any, ...]) -> tuple[Any, Any]:
        (x,) = primals
        (v,) = tangents
        x_arr = np.asarray(x, dtype=np.float64)
        v_arr = np.asarray(v, dtype=np.float64)
        return fn(x_arr), directional_jvp(fn, x_arr, v_arr, eps=1e-4)

    def jacfwd(fn: Callable[..., Any], argnums: int = 0) -> Callable[..., Any]:
        def wrapped(*args: Any) -> Any:
            target = args[argnums]
            if isinstance(target, dict):
                out: dict[str, Any] = {}
                for key, val in target.items():
                    h = 1e-6 * max(1.0, abs(float(val)))
                    dp, dm = dict(target), dict(target)
                    dp[key], dm[key] = float(val) + h, float(val) - h
                    ap, am = list(args), list(args)
                    ap[argnums], am[argnums] = dp, dm
                    out[key] = (np.asarray(fn(*ap)) - np.asarray(fn(*am))) / (2.0 * h)
                return out
            x_arr = np.asarray(target, dtype=np.float64)

            def sub(x: Array) -> Array:
                new_args = list(args)
                new_args[argnums] = x
                return np.asarray(fn(*new_args))

            return dense_fd_jacobian(sub, x_arr, method="central")

        return wrapped

    def vjp(fn: Callable[[Any], Any], x: Any) -> tuple[Any, Callable[[Any], tuple[Any]]]:
        x_arr = np.asarray(x, dtype=np.float64)
        J = dense_fd_jacobian(fn, x_arr, method="central")
        return fn(x_arr), lambda w: (J.T @ np.asarray(w),)

    def vmap(fn: Callable[..., Any], in_axes: tuple[Any, ...] = (0,)) -> Callable[..., Any]:
        def mapped(*args: Any) -> Any:
            batch_idx = next(i for i, ax in enumerate(in_axes) if ax is not None)
            results = []
            for item in args[batch_idx]:
                call_args = [item if i == batch_idx else arg for i, arg in enumerate(args)]
                results.append(fn(*call_args))
            return np.stack(results, axis=0)

        return mapped

    return SimpleNamespace(jit=jit, jvp=jvp, vjp=vjp, jacfwd=jacfwd, vmap=vmap), np


def test_parameter_set_and_lenses() -> None:
    """Verify ParameterSet dict/attr access, non-mutating copies, and lens behavior."""
    ps = ParameterSet(r=-0.1, g=1.0)
    assert ps["r"] == pytest.approx(-0.1)
    assert ps.g == pytest.approx(1.0)
    assert len(ps) == 2

    ps2 = ps.with_updated(r=0.5)
    assert ps["r"] == pytest.approx(-0.1)  # original untouched
    assert ps2["r"] == pytest.approx(0.5)

    lens = ps.lens("r")
    assert isinstance(lens, MappingParameterLens)
    assert lens.get(ps) == pytest.approx(-0.1)
    ps3 = lens.with_value(ps, 2.0)
    assert ps["r"] == pytest.approx(-0.1)
    assert ps3["r"] == pytest.approx(2.0)

    lens.set(ps, 3.0)
    assert ps["r"] == pytest.approx(3.0)

    scalar_lens = ScalarParameterLens("mu")
    assert scalar_lens.get(1.5) == pytest.approx(1.5)
    assert scalar_lens.with_value(1.5, 2.5) == pytest.approx(2.5)


def test_protocol_conformance_for_both_problem_classes() -> None:
    """Both legacy Problem and functional ContinuationProblem satisfy ContinuationProblemProtocol."""
    legacy = Problem()
    functional = ContinuationProblem(
        F=lambda u, p: p - u**2,
        u0=np.array([1.0]),
        params=1.0,
    )
    assert isinstance(legacy, ContinuationProblemProtocol)
    assert isinstance(functional, ContinuationProblemProtocol)


def test_functional_continuation_through_fold_with_scalar_param() -> None:
    """Continue 0 = p - u^2 through the fold at (u=0, p=0) without subclassing Equation."""
    prob = ContinuationProblem(
        F=lambda u, p: p - u**2,
        u0=np.array([1.0]),
        params=1.0,
        J=lambda u, p: np.array([[-2.0 * u[0]]]),
        dFdp=lambda u, p: np.ones_like(u),
        norm=lambda u, p: float(u[0]),
    )
    prob.settings.neigs = 1
    prob.continuation_stepper.ds = -0.1

    u_vals = [float(prob.u[0])]
    for _ in range(30):
        prob.continuation_step()
        u_vals.append(float(prob.u[0]))
        p = prob.get_continuation_parameter()
        assert abs(p - prob.u[0] ** 2) < 1e-7

    assert min(u_vals) < -0.5
    assert prob.bifurcation_diagram.parameter_name == "p"
    assert len(prob.bifurcation_diagram.active_branch.solutions) == 30
    # Stability flips across fold u = 0 (J = -2u changes sign from negative to positive)
    bifs = prob.bifurcation_diagram.active_branch.bifurcations()
    assert len(bifs) >= 1


def test_functional_sparse_pde_multi_parameter_and_purity() -> None:
    """Verify ContinuationProblem with ParameterSet, colored sparse FD, parameter switching, and pure evals."""
    N = 30
    L = sp.diags([1.0, -2.0, 1.0], [-1, 0, 1], shape=(N, N), format="csr")
    rhs_calls = 0

    def rhs(u: Array, p: ParameterSet) -> Array:
        nonlocal rhs_calls
        rhs_calls += 1
        return np.asarray(L.dot(u) + p["r"] * u - p["g"] * u**3)

    params = ParameterSet(r=1.0, g=1.0)
    u0 = np.ones(N) * 0.5
    prob = ContinuationProblem(
        F=rhs,
        u0=u0,
        params=params,
        param="r",
        sparsity=L,
    )
    prob.settings.neigs = 4

    # Solve to exact steady state at r=1, g=1
    prob.newton_solver.convergence_tolerance = 1e-10
    prob.newton_solve()
    assert np.max(np.abs(prob.rhs(prob.u))) < 1e-9

    # Sparse colored FD should evaluate rhs only 4 times (1 base + 3 colors), not N+1=31
    rhs_calls = 0
    J = prob.jacobian(prob.u)
    assert sp.issparse(J)
    assert rhs_calls == 4

    # Pure evaluations must NOT mutate prob.u or prob.params
    u_before = prob.u.copy()
    r_before = prob.get_continuation_parameter()
    df_dr = prob.eval_df_dp(prob.u, param="r")
    df_dg = prob.eval_df_dp(prob.u, param="g")
    np.testing.assert_array_equal(prob.u, u_before)
    assert prob.get_continuation_parameter() == r_before
    np.testing.assert_allclose(df_dr, prob.u, rtol=1e-6)
    np.testing.assert_allclose(df_dg, -(prob.u**3), rtol=1e-6)

    # Continue in r, then switch active parameter to g
    prob.continuation_stepper.ds = 0.05
    for _ in range(3):
        prob.continuation_step()
    assert prob.get_continuation_parameter() > r_before

    prob.set_active_parameter("g")
    assert prob.continuation_parameter_name == "g"
    assert prob.get_continuation_parameter() == pytest.approx(1.0)
    prob.new_branch()
    prob.continuation_stepper.ds = 0.05
    prob.continuation_step()
    assert prob.get_continuation_parameter() > 1.0
    assert np.max(np.abs(prob.rhs(prob.u))) < 1e-7

    # Save / load roundtrip
    snap = prob.save()
    prob.u = np.zeros(N)
    prob.set_continuation_parameter(99.0)
    prob.load(snap)
    np.testing.assert_allclose(prob.u, snap["u"])
    assert prob.get_continuation_parameter() == pytest.approx(snap["p"])


def test_functional_problem_with_dataclass_params() -> None:
    """Verify AttributeParameterLens works seamlessly with dataclass parameter objects."""

    @dataclass
    class Params:
        mu: float = 0.5
        beta: float = 1.0

    prob = ContinuationProblem(
        F=lambda u, p: p.mu - p.beta * u**2,
        u0=np.array([np.sqrt(0.5)]),
        params=Params(),
        param="mu",
    )
    prob.settings.neigs = 0
    prob.continuation_stepper.ds = 0.1
    prob.continuation_step()
    assert prob.get_continuation_parameter() > 0.5
    assert abs(prob.params.mu - prob.params.beta * prob.u[0] ** 2) < 1e-7


def test_continuation_problem_from_jax_factory() -> None:
    """Verify ContinuationProblem.from_jax wires colored AD Jacobian, exact dFdp, and parameter switching."""
    fake_jax, fake_jnp = _make_fake_jax()
    N = 8
    L = sp.diags([1.0, -2.0, 1.0], [-1, 0, 1], shape=(N, N), format="csr")
    L_dense = L.toarray()

    def f(u: Array, p: dict[str, float]) -> Array:
        return L_dense @ u + p["r"] * u - p["g"] * u**3

    prob = ContinuationProblem.from_jax(
        f=f,
        u0=np.ones(N) * 0.6,
        params=ParameterSet(r=1.0, g=1.0),
        param="r",
        sparsity=L,
        jit=False,
        jax_module=fake_jax,
        jnp_module=fake_jnp,
    )
    prob.settings.neigs = 0
    prob.newton_solve()
    assert np.max(np.abs(prob.rhs(prob.u))) < 1e-7

    drhs = prob.drhs_dp(prob.u)
    assert drhs is not None
    np.testing.assert_allclose(drhs, prob.u, rtol=1e-5)

    prob.continuation_stepper.ds = 0.05
    prob.continuation_step()
    assert np.max(np.abs(prob.rhs(prob.u))) < 1e-7

    # Switching parameter updates the AD dFdp callback automatically
    prob.set_active_parameter("g")
    drhs_g = prob.drhs_dp(prob.u)
    assert drhs_g is not None
    np.testing.assert_allclose(drhs_g, -(prob.u**3), rtol=1e-5)


def test_legacy_problem_accepts_parameter_lens() -> None:
    """Verify legacy Problem.continuation_parameter also supports ParameterLens instances."""

    class LinearEq(Equation):
        def __init__(self) -> None:
            super().__init__(shape=(1,))
            self.p = 0.0

        def rhs(self, u: Array) -> Array:
            return -u + self.p

    prob = Problem()
    eq = LinearEq()
    prob.add_equation(eq)
    prob.u = np.array([0.0])
    prob.continuation_parameter = AttributeParameterLens("p", target=eq)
    prob.settings.neigs = 0
    prob.continuation_stepper.ds = 0.2

    prob.continuation_step()
    assert prob.continuation_parameter_name == "p"
    assert prob.get_continuation_parameter() > 0.0
    np.testing.assert_allclose(prob.u, [prob.get_continuation_parameter()], atol=1e-7)
