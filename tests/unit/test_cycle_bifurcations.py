"""Unit tests for cycle bifurcations (LPC, PD, BPC, NS), branch switching, localization, and 2-param curves."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.integrate

from bice import ParameterSet
from bice.continuation.collocation import OrthogonalCollocationProblem
from bice.continuation.cycle_bifurcations import (
    classify_cycle_bifurcation,
    continue_cycle_bifurcation_curve,
    continue_periodic_orbit,
    locate_cycle_bifurcation,
    switch_period_doubling,
)
from bice.core.types import Array, Matrix


def test_bautin_fold_of_cycles_lpc_and_2param_curve() -> None:
    """Detect LPC, locate exact b1 = -b2^2 / 4, and continue 2-parameter LPC parabola on Bautin normal form."""
    omega = 2.0
    T_exact = 2.0 * np.pi / omega

    def bautin(u: Array, p: ParameterSet) -> Array:
        x, y = u
        r2 = x * x + y * y
        return np.array(
            [
                p["b1"] * x - omega * y + p["b2"] * x * r2 - x * r2 * r2,
                omega * x + p["b1"] * y + p["b2"] * y * r2 - y * r2 * r2,
            ]
        )

    # For b2 = 1.0: upper (stable) cycle exists for b1 > -0.25 with r^2 = (b2 + sqrt(b2^2 + 4*b1)) / 2
    # Exact Fold of Cycles (LPC) is at b1 = -b2^2 / 4 = -0.25, r = sqrt(0.5)
    params = ParameterSet(b1=0.0, b2=1.0)
    coll = OrthogonalCollocationProblem(F=bautin, N=2, params=params, param="b1", ntst=10, m=4)
    r0 = 1.0  # r^2 = 1.0 at b1=0, b2=1
    U0 = coll.pack_orbit(lambda tau: np.array([r0 * np.cos(2 * np.pi * tau), r0 * np.sin(2 * np.pi * tau)]), T=T_exact)

    # Continue downward in b1 through the Fold of Cycles at b1 = -0.25
    branch = continue_periodic_orbit(coll, U0, ds=-0.25, max_steps=20, p_lims=(-0.5, 0.2), ds_max=0.3)
    lpcs = [pt for pt in branch.bifurcations() if pt.bifurcation == "LPC"]
    assert len(lpcs) >= 1
    assert float(np.min(branch.p_vals())) == pytest.approx(-0.25, abs=2e-2)

    # Localize exact LPC to < 1e-9 using minimally augmented locate_fold
    lpc_pt = locate_cycle_bifurcation(coll, lpcs[0].U, lpcs[0].p, kind="LPC", tol=1e-9)
    assert lpc_pt.converged
    assert lpc_pt.p == pytest.approx(-0.25, abs=1e-8)

    # Continue 2-parameter LPC curve across b2 in [1.1, 1.2, 1.3, 1.4] -> exact b1 = -b2^2 / 4!
    lpc_curve = continue_cycle_bifurcation_curve(
        coll,
        lpc_pt,
        param1="b1",
        param2="b2",
        p2_steps=[1.1, 1.2, 1.3, 1.4],
        tol=1e-8,
    )
    assert lpc_curve.kind == "LPC"
    assert len(lpc_curve.points) == 5
    np.testing.assert_allclose(lpc_curve.p1_vals(), -0.25 * lpc_curve.p2_vals() ** 2, atol=1e-7)


def test_neimark_sacker_detection_localization_and_2param_curve() -> None:
    """Detect NS, localize exact mu = alpha, and continue 2-parameter NS line on 4D coupled oscillator."""
    omega, nu = 2.0, 1.7
    T_exact = 2.0 * np.pi / omega

    def ns_rhs(u: Array, p: ParameterSet) -> Array:
        x, y, z, w = u
        r1 = x * x + y * y
        r2 = z * z + w * w
        mu, alpha = p["mu"], p["alpha"]
        return np.array(
            [
                mu * x - omega * y - x * r1,
                omega * x + mu * y - y * r1,
                (mu - alpha) * z - nu * w - z * r2,
                nu * z + (mu - alpha) * w - w * r2,
            ]
        )

    params = ParameterSet(mu=0.35, alpha=0.5)
    coll = OrthogonalCollocationProblem(F=ns_rhs, N=4, params=params, param="mu", ntst=10, m=4)
    r0 = np.sqrt(params["mu"])
    U0 = coll.pack_orbit(
        lambda tau: np.array([r0 * np.cos(2 * np.pi * tau), r0 * np.sin(2 * np.pi * tau), 0.0, 0.0]),
        T=T_exact,
    )

    branch = continue_periodic_orbit(coll, U0, ds=0.15, max_steps=12, p_lims=(0.2, 0.8), ds_max=0.2)
    nss = [pt for pt in branch.bifurcations() if pt.bifurcation == "NS"]
    assert len(nss) == 1

    # Locate exact NS at mu == alpha == 0.5
    ns_idx = branch.points.index(nss[0])
    p_left = branch.points[ns_idx - 1].p
    p_right = branch.points[ns_idx].p
    ns_pt = locate_cycle_bifurcation(coll, branch.points[ns_idx - 1].U, p_left, kind="NS", p_b=p_right, tol=1e-8)
    assert ns_pt.converged
    assert ns_pt.p == pytest.approx(0.5, abs=1e-7)
    assert abs(abs(ns_pt.critical_multiplier) - 1.0) < 1e-6

    # Continue 2-parameter NS curve in (mu, alpha): exact mu == alpha!
    ns_curve = continue_cycle_bifurcation_curve(
        coll,
        ns_pt,
        param1="mu",
        param2="alpha",
        p2_steps=[0.6, 0.7, 0.8],
        bracket_half_width=0.1,
        tol=1e-7,
    )
    assert ns_curve.kind == "NS"
    assert len(ns_curve.points) == 4
    np.testing.assert_allclose(ns_curve.p1_vals(), ns_curve.p2_vals(), atol=1e-6)


def test_rossler_period_doubling_switch_and_2param_curve() -> None:
    """Detect Rossler Period-Doubling (PD), switch onto the exact period-2 cycle, and track the 2-param PD curve."""

    def rossler(u: Array, p: ParameterSet) -> Array:
        x, y, z = u
        return np.array([-y - z, x + p["a"] * y, p["b"] + z * (x - p["c"])])

    def rossler_jac(u: Array, p: ParameterSet) -> Matrix:
        x, _, z = u
        return np.array([[0.0, -1.0, -1.0], [1.0, p["a"], 0.0], [z, 0.0, x - p["c"]]])

    # Standard Rossler parameters: a=0.2, b=0.2; first PD occurs at c ≈ 2.832
    params = ParameterSet(c=2.4, a=0.2, b=0.2)
    # Integrate to settle onto the stable period-1 limit cycle at c = 2.4
    sol1 = scipy.integrate.solve_ivp(lambda t, y: rossler(y, params), (0.0, 120.0), [1.0, 0.0, 0.0], method="DOP853", rtol=1e-9, atol=1e-11)
    # Capture one clean period using upward crossings of y = 0
    ev = lambda t, y: y[1]  # noqa: E731
    ev.direction = 1  # type: ignore[attr-defined]
    sol2 = scipy.integrate.solve_ivp(
        lambda t, y: rossler(y, params),
        (0.0, 20.0),
        sol1.y[:, -1],
        method="DOP853",
        dense_output=True,
        rtol=1e-10,
        atol=1e-12,
        events=ev,
    )
    t0, t1 = float(sol2.t_events[0][0]), float(sol2.t_events[0][1])
    T0 = t1 - t0

    coll = OrthogonalCollocationProblem(F=rossler, N=3, params=params, param="c", ntst=18, m=4, J=rossler_jac)
    U0 = coll.pack_orbit(lambda tau: np.asarray(sol2.sol(t0 + tau * T0)), T=T0)
    prob0 = coll.to_continuation_problem(U0)
    prob0.newton_solver.convergence_tolerance = 1e-10
    prob0.newton_solve()

    # Continue period-1 cycle in c from 2.4 past PD (~2.832) to 3.1
    branch = continue_periodic_orbit(coll, prob0.u, ds=0.5, max_steps=20, p_lims=(2.0, 3.2), ds_max=0.6)
    pds = [pt for pt in branch.bifurcations() if pt.bifurcation == "PD"]
    assert len(pds) == 1

    # Localize exact PD bifurcation point (c_PD ≈ 2.832, multiplier = -1.0)
    pd_idx = branch.points.index(pds[0])
    pd_pt = locate_cycle_bifurcation(
        coll,
        branch.points[pd_idx - 1].U,
        branch.points[pd_idx - 1].p,
        kind="PD",
        p_b=branch.points[pd_idx].p,
        tol=1e-7,
    )
    assert pd_pt.converged
    assert pd_pt.p == pytest.approx(2.832, abs=0.02)
    assert pd_pt.critical_multiplier.real == pytest.approx(-1.0, abs=1e-5)

    # Automatic Period-Doubling branch switch onto the period-2 limit cycle at c = c_PD + 0.15!
    coll_p2, U_p2 = switch_period_doubling(coll, pd_pt.U, pd_pt.p, amplitude=0.1, delta_p=0.15, correct=True)
    assert coll_p2.ntst == 2 * coll.ntst
    assert float(U_p2[-1]) == pytest.approx(2.0 * pd_pt.T, rel=0.05)
    assert float(np.max(np.abs(coll_p2.rhs(U_p2)))) < 1e-8

    # Verify the switched orbit is genuinely period-2 (first half != second half!)
    stages_p2 = U_p2[:-1].reshape((2, coll.ntst * coll.m, 3))
    assert float(np.linalg.norm(stages_p2[0] - stages_p2[1])) > 0.5

    # Track 2-parameter PD curve in (c, a) across a = [0.21, 0.22]
    pd_curve = continue_cycle_bifurcation_curve(
        coll,
        pd_pt,
        param1="c",
        param2="a",
        p2_steps=[0.21, 0.22],
        bracket_half_width=0.15,
        tol=1e-6,
    )
    assert pd_curve.kind == "PD"
    assert len(pd_curve.points) == 3
    for pt in pd_curve.points:
        assert any(abs(m + 1.0) < 1e-4 for m in pt.multipliers)


def test_classify_cycle_bifurcation_bpc() -> None:
    """Verify Branch Point of Cycles (BPC) classification when +1 crosses without tangent flip."""
    prev_m = np.array([1.0 + 0j, 0.95 + 0j])
    curr_m = np.array([1.05 + 0j, 1.0 + 0j])
    kind, crit = classify_cycle_bifurcation(prev_m, curr_m, prev_tangent_p=0.5, curr_tangent_p=0.5)
    assert kind == "BPC"
    assert crit is not None and abs(crit - 1.05) < 1e-6
