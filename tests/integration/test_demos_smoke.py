"""Executable headless smoke tests for Phase 4 benchmark and interoperability demos."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from bice import load_diagram
from bice.demos.fitzhugh_nagumo_hopf import run_demo as run_fhn_demo
from bice.demos.interop_brusselator_pde import run_demo as run_brusselator_demo
from bice.demos.interop_matrix_free_krylov import run_demo as run_krylov_demo
from bice.demos.lorenz_periodic_orbit import run_demo as run_lorenz_demo


def test_fitzhugh_nagumo_hopf_demo(tmp_path: Path) -> None:
    """Verify FitzHugh-Nagumo Hopf localization, collocation PO continuation, and persistence."""
    out = tmp_path / "fhn.npz"
    res = run_fhn_demo(save_path=out)
    assert 0.3 < res["hopf_I"] < 0.4
    assert res["hopf_omega"] > 0.1
    assert np.isfinite(res["first_lyapunov"])
    assert res["n_cycle_points"] >= 4
    assert res["last_period"] > 10.0

    loaded = load_diagram(out)
    assert len(loaded.active_branch.solutions) == res["n_cycle_points"]
    assert "period" in loaded.active_branch.solutions[0].observables


def test_lorenz_hopf_demo() -> None:
    """Verify Lorenz subcritical Hopf bifurcation matches exact analytical r_H = 470/19."""
    res = run_lorenz_demo()
    assert res["r_hopf"] == pytest.approx(res["r_exact"], rel=1e-6)
    sigma, beta = 10.0, 8.0 / 3.0
    omega_exact = np.sqrt(2.0 * sigma * beta * (sigma + 1.0) / (sigma - beta - 1.0))
    assert res["omega"] == pytest.approx(omega_exact, rel=1e-5)
    assert res["first_lyapunov"] > 0.0  # subcritical Hopf


def test_matrix_free_krylov_bratu_demo(tmp_path: Path) -> None:
    """Verify matrix-free Newton-Krylov, bordered solve, eigensolver, events, and storage."""
    out = tmp_path / "bratu_krylov.npz"
    res = run_krylov_demo(n=24, save_path=out)
    assert res["n_steps"] == 3
    assert 0.25 < res["max_u_at_2"] < 0.45
    assert res["tangent_y"] == pytest.approx(1.0, abs=1e-12)
    assert res["tangent_norm"] > 0.0
    assert res["rightmost_eig"] < 0.0  # lower branch is stable

    loaded = load_diagram(out)
    assert len(loaded.active_branch.solutions) == 3
    assert loaded.active_branch.solutions[-1].data["u"].shape == (24,)
    assert "l2_norm" in loaded.active_branch.solutions[-1].observables


def test_brusselator_external_sparse_pde_demo(tmp_path: Path) -> None:
    """Verify 1D Brusselator PDE external-sparse Hopf localization, curve continuation, and storage."""
    out = tmp_path / "brusselator_hopf.npz"
    res = run_brusselator_demo(save_path=out)
    assert 4.9 < res["hopf_b"] < 5.5
    assert res["hopf_omega"] > 1.0
    assert np.isfinite(res["first_lyapunov"])
    assert res["n_curve_points"] >= 4
    assert res["n_events"] == res["n_curve_points"]

    loaded = load_diagram(out)
    assert len(loaded.active_branch.solutions) == res["n_curve_points"]
    assert "omega" in loaded.active_branch.solutions[0].observables
