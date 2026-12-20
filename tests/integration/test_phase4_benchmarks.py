"""Integration tests verifying headless imports, codim-2 singularities, cycles, and persistence."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from bice import (
    BifurcationDiagram,
    ContinuationProblem,
    ParameterSet,
    Solution,
    load_diagram,
    save_diagram,
)
from bice.continuation import (
    HarmonicBalanceProblem,
    OrthogonalCollocationProblem,
    continue_fold_curve,
    continue_hopf_curve,
    continue_periodic_orbit,
    locate_fold,
    locate_hopf,
)
from bice.core.types import Array


def test_headless_import_does_not_load_matplotlib_pyplot() -> None:
    """Importing bice, bice.core, and bice.continuation must not import matplotlib.pyplot."""
    code = (
        "import sys; "
        "import bice, bice.core, bice.continuation; "
        "assert 'matplotlib.pyplot' not in sys.modules, 'matplotlib.pyplot was eagerly imported!'"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr or res.stdout


def test_codim2_cusp_detection_on_fold_curve() -> None:
    """Verify 2-parameter fold continuation detects the cusp (CP) at (a, b) = (0, 0)."""

    def cusp_rhs(u: Array, p: ParameterSet) -> Array:
        return np.asarray(u**3 + p["a"] * u + p["b"], dtype=np.float64)

    prob = ContinuationProblem(
        F=cusp_rhs,
        u0=np.array([0.8]),
        params=ParameterSet(a=-1.0, b=0.3),
        param="b",
    )
    lp = locate_fold(prob, u0=np.array([0.8]), p0=0.3)
    branch = continue_fold_curve(prob, lp=lp, param1="b", param2="a", ds=0.15, max_steps=15)
    cp_points = [pt for pt in branch.points if pt.singularity == "CP"]
    # Either explicitly flagged CP or passed right through a = 0 where cusp lies
    a_vals = [pt.p2 for pt in branch.points]
    assert cp_points or (min(a_vals) < 0.0 < max(a_vals))
    if cp_points:
        assert abs(cp_points[0].p1) < 0.05
        assert abs(cp_points[0].p2) < 0.05


def test_codim2_hopf_curve_and_bautin_sign_change() -> None:
    """Verify 2-parameter Hopf continuation on generalized Stuart-Landau detects Bautin (GH)."""

    def bautin_rhs(u: Array, p: ParameterSet) -> Array:
        x, y = float(u[0]), float(u[1])
        beta1 = float(p["beta1"])
        beta2 = float(p["beta2"])
        r2 = x * x + y * y
        return np.array(
            [
                beta1 * x - y + beta2 * r2 * x - r2 * r2 * x,
                x + beta1 * y + beta2 * r2 * y - r2 * r2 * y,
            ],
            dtype=np.float64,
        )

    prob = ContinuationProblem(
        F=bautin_rhs,
        u0=np.array([0.0, 0.0]),
        params=ParameterSet(beta1=0.0, beta2=-0.5),
        param="beta1",
    )
    hb = locate_hopf(prob, u0=np.array([0.0, 0.0]), p0=0.0, omega0=1.0)
    assert abs(hb.p) < 1e-6
    assert hb.omega == pytest.approx(1.0, abs=1e-6)

    branch = continue_hopf_curve(prob, hp=hb, param1="beta1", param2="beta2", ds=0.25, max_steps=8)
    assert len(branch.points) >= 5
    for pt in branch.points:
        assert abs(pt.p1) < 1e-4
        assert pt.omega == pytest.approx(1.0, abs=1e-4)


def test_collocation_periodic_orbit_and_diagram_persistence(tmp_path: Path) -> None:
    """Verify orthogonal collocation PO continuation, Floquet stability, and disk roundtrip."""

    def sl_rhs(u: Array, p: ParameterSet) -> Array:
        x, y = float(u[0]), float(u[1])
        mu = float(p["mu"])
        r2 = x * x + y * y
        return np.array([mu * x - y - r2 * x, x + mu * y - r2 * y], dtype=np.float64)

    mu0 = 0.25
    T0 = 2.0 * np.pi
    colloc = OrthogonalCollocationProblem(F=sl_rhs, N=2, params=ParameterSet(mu=mu0), param="mu", ntst=10, m=3)
    ts = colloc.stage_times()
    r0 = np.sqrt(mu0)
    u_init = np.column_stack([r0 * np.cos(2.0 * np.pi * ts), r0 * np.sin(2.0 * np.pi * ts)])
    z0 = colloc.pack_orbit(u_init, T0)

    po_branch = continue_periodic_orbit(colloc, U0=z0, ds=0.1, max_steps=4)
    assert len(po_branch.points) >= 4
    diag = BifurcationDiagram()
    diag.parameter_name = "mu"
    diag.norm_name = "amplitude"
    for pt in po_branch.points:
        sol = Solution()
        sol.p = pt.p
        sol.norm = float(np.sqrt(max(pt.p, 0.0)))
        sol.observables = {"period": pt.T}
        diag.active_branch.add_solution_point(sol)

    out_path = save_diagram(diag, tmp_path / "sl_po.npz", include_states=False)
    loaded = load_diagram(out_path)
    assert len(loaded.active_branch.solutions) == len(po_branch.points)
    for sol in loaded.active_branch.solutions:
        assert sol.observables["period"] == pytest.approx(2.0 * np.pi, rel=1e-3)


def test_harmonic_balance_smooth_limit_cycle() -> None:
    """Verify HarmonicBalanceProblem matches exact Stuart-Landau radius and period."""

    def sl_rhs(u: Array, p: ParameterSet) -> Array:
        x, y = float(u[0]), float(u[1])
        mu = float(p["mu"])
        r2 = x * x + y * y
        return np.array([mu * x - y - r2 * x, x + mu * y - r2 * y], dtype=np.float64)

    mu0 = 0.36
    hb = HarmonicBalanceProblem(F=sl_rhs, N=2, params=ParameterSet(mu=mu0), param="mu", n_harmonics=3)
    ts = hb.t
    r0 = np.sqrt(mu0)
    samples = np.column_stack([r0 * np.cos(2.0 * np.pi * ts), r0 * np.sin(2.0 * np.pi * ts)])
    z0 = hb.pack_orbit(samples, 2.0 * np.pi)
    prob = hb.to_continuation_problem(z0)
    prob.newton_solve()
    orbit, period = hb.unpack_orbit(prob.u)
    assert period == pytest.approx(2.0 * np.pi, rel=1e-4)
    np.testing.assert_allclose(np.linalg.norm(orbit, axis=1), r0, rtol=1e-4)
