"""Unit tests for codimension-2 equilibrium continuation (Fold, Hopf, BP curves) and CP/BT/GH/ZH/HH detection."""

from __future__ import annotations

import numpy as np
import pytest

from bice import ContinuationProblem, ParameterSet
from bice.continuation.codim1 import locate_branch_point, locate_fold, locate_hopf
from bice.continuation.codim2 import (
    continue_branch_point_curve,
    continue_fold_curve,
    continue_hopf_curve,
)
from bice.core.types import Array, Matrix


def test_fold_curve_cusp_normal_form_and_cp_detection() -> None:
    """Continue Fold curve of p1 + p2 * u - u^3 = 0 through the Cusp (CP) at (0, 0)."""
    prob = ContinuationProblem(
        F=lambda u, p: p["p1"] + p["p2"] * u - u**3,
        u0=np.array([1.0 / np.sqrt(3.0)]),
        params=ParameterSet(p1=-2.0 / (3.0 * np.sqrt(3.0)), p2=1.0),
        param="p1",
        J=lambda u, p: np.array([[p["p2"] - 3.0 * u[0] ** 2]]),
        dFdp=lambda u, p: np.ones_like(u),
    )
    prob.settings.neigs = None
    lp = locate_fold(prob, tol=1e-11)
    assert lp.converged

    curve = continue_fold_curve(
        prob,
        lp,
        param1="p1",
        param2="p2",
        ds=-0.1,
        max_steps=65,
        p2_lims=(-0.5, 1.5),
        ds_max=0.15,
    )
    assert curve.kind == "LP"
    assert len(curve.points) >= 15

    # Every point on the cusp fold curve satisfies 27 * p1^2 == 4 * p2^3
    p1s = curve.p1_vals()
    p2s = curve.p2_vals()
    np.testing.assert_allclose(27.0 * p1s**2, 4.0 * p2s**3, atol=1e-4)

    # Curve turns cleanly around the cusp (p1 changes sign from < 0 to > 0) and detects CP near (0, 0)
    assert float(np.min(p1s)) < -0.2
    assert float(np.max(p1s)) > 0.2
    cps = [pt for pt in curve.singularities() if pt.singularity == "CP"]
    assert len(cps) >= 1
    assert abs(cps[0].p1) < 0.15 and abs(cps[0].p2) < 0.25


def test_bogdanov_takens_fold_and_hopf_curves() -> None:
    """Verify exact Fold curve (b1 = b2^2 / 4) and Hopf curve (b1 = 0, omega = sqrt(-b2)) both detect BT at (0, 0)."""

    def bt_rhs(u: Array, p: ParameterSet) -> Array:
        x, y = u
        return np.array([y, p["b1"] + p["b2"] * x + x * x - x * y])

    def bt_jac(u: Array, p: ParameterSet) -> Matrix:
        x, y = u
        return np.array([[0.0, 1.0], [p["b2"] + 2.0 * x - y, -x]])

    # 1. Fold curve across b2 = 0: exact b1 = b2^2 / 4, BT at (0, 0) where w^T v = 0 changes sign
    prob_lp = ContinuationProblem(
        F=bt_rhs,
        u0=np.array([-0.4, 0.0]),
        params=ParameterSet(b1=0.16, b2=0.8),
        param="b1",
        J=bt_jac,
        dFdp=lambda u, p: np.array([0.0, 1.0]),
    )
    prob_lp.settings.neigs = None
    lp = locate_fold(prob_lp, tol=1e-11)
    assert lp.converged

    lp_curve = continue_fold_curve(
        prob_lp,
        lp,
        param1="b1",
        param2="b2",
        ds=-0.1,
        max_steps=25,
        p2_lims=(-1.0, 1.0),
        ds_max=0.15,
    )
    np.testing.assert_allclose(lp_curve.p1_vals(), 0.25 * lp_curve.p2_vals() ** 2, atol=1e-5)
    bts_lp = [pt for pt in lp_curve.singularities() if pt.singularity == "BT"]
    assert len(bts_lp) == 1
    assert abs(bts_lp[0].p1) < 0.05 and abs(bts_lp[0].p2) < 0.2

    # 2. Hopf curve approaching b2 = 0 from b2 < 0: exact b1 = 0, omega = sqrt(-b2), BT as omega -> 0
    prob_hp = ContinuationProblem(
        F=bt_rhs,
        u0=np.array([0.0, 0.0]),
        params=ParameterSet(b1=0.05, b2=-0.8),
        param="b1",
        J=bt_jac,
        dFdp=lambda u, p: np.array([0.0, 1.0]),
    )
    prob_hp.settings.neigs = None
    hp = locate_hopf(prob_hp, omega0=0.85, tol=1e-11)
    assert hp.converged
    assert hp.p == pytest.approx(0.0, abs=1e-10)
    assert hp.omega == pytest.approx(np.sqrt(0.8), abs=1e-10)

    hp_curve = continue_hopf_curve(
        prob_hp,
        hp,
        param1="b1",
        param2="b2",
        ds=0.08,
        max_steps=40,
        bt_omega_tol=0.12,
        ds_max=0.1,
    )
    assert hp_curve.kind == "HP"
    np.testing.assert_allclose(hp_curve.p1_vals(), 0.0, atol=1e-6)
    # Verify exact omega^2 == -b2 along the Hopf curve
    np.testing.assert_allclose(hp_curve.omega_vals() ** 2, -hp_curve.p2_vals(), atol=1e-4)
    bts_hp = [pt for pt in hp_curve.singularities() if pt.singularity == "BT"]
    assert len(bts_hp) == 1
    assert abs(bts_hp[0].p2) < 0.05


def test_hopf_curve_bautin_gh_and_brusselator() -> None:
    """Verify Bautin (GH) detection on Bautin normal form and exact nonlinear Hopf curve b = 1 + a^2 on Brusselator."""
    # 1. Bautin normal form: Hopf curve at b1 = 0, l1 = 2 * b2 / omega -> GH at b2 = 0
    omega0 = 2.0

    def bautin_rhs(u: Array, p: ParameterSet) -> Array:
        x, y = u
        r2 = x * x + y * y
        return np.array(
            [
                p["b1"] * x - omega0 * y + p["b2"] * x * r2 - x * r2 * r2,
                omega0 * x + p["b1"] * y + p["b2"] * y * r2 - y * r2 * r2,
            ]
        )

    prob_gh = ContinuationProblem(
        F=bautin_rhs,
        u0=np.array([0.0, 0.0]),
        params=ParameterSet(b1=-0.05, b2=-0.4),
        param="b1",
    )
    prob_gh.settings.neigs = None
    hp_gh = locate_hopf(prob_gh, omega0=1.9, tol=1e-11)
    assert hp_gh.converged

    gh_curve = continue_hopf_curve(
        prob_gh,
        hp_gh,
        param1="b1",
        param2="b2",
        ds=0.1,
        max_steps=12,
        p2_lims=(-0.6, 0.6),
        ds_max=0.12,
    )
    np.testing.assert_allclose(gh_curve.p1_vals(), 0.0, atol=1e-6)
    ghs = [pt for pt in gh_curve.singularities() if pt.singularity == "GH"]
    assert len(ghs) == 1
    assert abs(ghs[0].p2) < 0.15

    # 2. Brusselator nonlinear Hopf curve: b = 1 + a^2, omega = a
    def bruss_rhs(u: Array, p: ParameterSet) -> Array:
        x, y = u
        a, b = p["a"], p["b"]
        return np.array([a - (b + 1.0) * x + x * x * y, b * x - x * x * y])

    def bruss_jac(u: Array, p: ParameterSet) -> Matrix:
        x, y = u
        b = p["b"]
        return np.array([[-(b + 1.0) + 2.0 * x * y, x * x], [b - 2.0 * x * y, -x * x]])

    prob_br = ContinuationProblem(
        F=bruss_rhs,
        u0=np.array([1.0, 1.9]),
        params=ParameterSet(b=1.9, a=1.0),
        param="b",
        J=bruss_jac,
    )
    prob_br.settings.neigs = None
    hp_br = locate_hopf(prob_br, omega0=0.95, tol=1e-11)
    br_curve = continue_hopf_curve(
        prob_br,
        hp_br,
        param1="b",
        param2="a",
        ds=0.1,
        max_steps=10,
        detect_codim2=False,
        ds_max=0.2,
    )
    a_vals = br_curve.p2_vals()
    b_vals = br_curve.p1_vals()
    np.testing.assert_allclose(b_vals, 1.0 + a_vals**2, atol=1e-6)
    np.testing.assert_allclose(br_curve.omega_vals(), a_vals, atol=1e-6)


def test_hopf_curve_zero_hopf_and_hopf_hopf_detection() -> None:
    """Verify Zero-Hopf (ZH) and Hopf-Hopf (HH) detection along Hopf curves."""

    # 1. Zero-Hopf (ZH): Hopf in (x, y) at b1 = 0, omega = 2; independent real mode z' = b2*z - z^3
    def zh_rhs(u: Array, p: ParameterSet) -> Array:
        x, y, z = u
        r2 = x * x + y * y
        return np.array(
            [
                p["b1"] * x - 2.0 * y - x * r2,
                2.0 * x + p["b1"] * y - y * r2,
                p["b2"] * z - z**3,
            ]
        )

    prob_zh = ContinuationProblem(
        F=zh_rhs,
        u0=np.zeros(3),
        params=ParameterSet(b1=0.0, b2=-0.35),
        param="b1",
    )
    prob_zh.settings.neigs = None
    hp_zh = locate_hopf(prob_zh, omega0=2.0, tol=1e-11)
    zh_curve = continue_hopf_curve(prob_zh, hp_zh, param1="b1", param2="b2", ds=0.1, max_steps=10, ds_max=0.12)
    zhs = [pt for pt in zh_curve.singularities() if pt.singularity == "ZH"]
    assert len(zhs) == 1
    assert abs(zhs[0].p2) < 0.15

    # 2. Hopf-Hopf (HH): Hopf 1 (b1=0, w1=2.0) + Hopf 2 (b2 crossing 0, w2=3.5)
    def hh_rhs(u: Array, p: ParameterSet) -> Array:
        x1, y1, x2, y2 = u
        r1 = x1 * x1 + y1 * y1
        r2 = x2 * x2 + y2 * y2
        return np.array(
            [
                p["b1"] * x1 - 2.0 * y1 - x1 * r1,
                2.0 * x1 + p["b1"] * y1 - y1 * r1,
                p["b2"] * x2 - 3.5 * y2 - x2 * r2,
                3.5 * x2 + p["b2"] * y2 - y2 * r2,
            ]
        )

    prob_hh = ContinuationProblem(
        F=hh_rhs,
        u0=np.zeros(4),
        params=ParameterSet(b1=0.0, b2=-0.35),
        param="b1",
    )
    prob_hh.settings.neigs = None
    hp_hh = locate_hopf(prob_hh, omega0=2.0, tol=1e-11)
    hh_curve = continue_hopf_curve(prob_hh, hp_hh, param1="b1", param2="b2", ds=0.1, max_steps=10, ds_max=0.12)
    hhs = [pt for pt in hh_curve.singularities() if pt.singularity == "HH"]
    assert len(hhs) == 1
    assert abs(hhs[0].p2) < 0.15


def test_branch_point_curve_2param_pitchfork() -> None:
    """Verify 2-parameter Branch Point curve tracks exact p1 = p2^2 on (p1 - p2^2) * u - u^3 = 0."""
    prob = ContinuationProblem(
        F=lambda u, p: (p["p1"] - p["p2"] ** 2) * u - u**3,
        u0=np.array([0.15]),
        params=ParameterSet(p1=0.35, p2=0.5),
        param="p1",
        J=lambda u, p: np.array([[p["p1"] - p["p2"] ** 2 - 3.0 * u[0] ** 2]]),
        dFdp=lambda u, p: u,
    )
    bp = locate_branch_point(prob, tol=1e-11)
    assert bp.converged
    assert bp.p == pytest.approx(0.25, abs=1e-10)

    bp_curve = continue_branch_point_curve(
        prob,
        bp,
        param1="p1",
        param2="p2",
        ds=0.1,
        max_steps=12,
        ds_max=0.2,
    )
    assert bp_curve.kind == "BP"
    np.testing.assert_allclose(bp_curve.p1_vals(), bp_curve.p2_vals() ** 2, atol=1e-6)
    for pt in bp_curve.points:
        assert abs(pt.test_values["mu"]) < 1e-8
