"""
Headless demo: FitzHugh-Nagumo Hopf bifurcation and periodic-orbit continuation.

Demonstrates:
- Equilibrium Hopf localization with ``locate_hopf``
- Normal form / first Lyapunov coefficient via ``compute_hopf_normal_form``
- Limit-cycle continuation with ``OrthogonalCollocationProblem`` and Floquet stability
- Pickle-free diagram persistence via ``save_diagram``
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from bice import BifurcationDiagram, ContinuationProblem, ParameterSet, Solution, save_diagram
from bice.continuation import (
    OrthogonalCollocationProblem,
    compute_hopf_normal_form,
    continue_periodic_orbit,
    locate_hopf,
    switch_hopf_branch,
)
from bice.core.types import Array


def fhn_rhs(u: Array, params: ParameterSet) -> Array:
    """FitzHugh-Nagumo ODE right-hand side."""
    v, w = float(u[0]), float(u[1])
    I_ext = float(params["I"])
    a = float(params["a"])
    b = float(params["b"])
    eps = float(params["eps"])
    return np.array(
        [
            v - (v**3) / 3.0 - w + I_ext,
            eps * (v + a - b * w),
        ],
        dtype=np.float64,
    )


def run_demo(save_path: str | Path | None = None) -> dict[str, Any]:
    """Run the headless FitzHugh-Nagumo Hopf + periodic-orbit demo."""
    params = ParameterSet(I=0.35, a=0.7, b=0.8, eps=0.08)
    u_guess = np.array([-0.9, -0.3])
    prob = ContinuationProblem(F=fhn_rhs, u0=u_guess, params=params, param="I")
    prob.newton_solve()

    # 1. Localize the lower Hopf bifurcation and compute its normal form
    hopf = locate_hopf(prob, u0=prob.u, p0=float(params["I"]))
    nf = compute_hopf_normal_form(prob, hopf)

    # 2. Switch to the emerging periodic orbit using orthogonal collocation
    colloc = OrthogonalCollocationProblem(
        F=fhn_rhs,
        N=2,
        params=ParameterSet(I=hopf.p, a=0.7, b=0.8, eps=0.08),
        param="I",
        ntst=12,
        m=3,
    )
    guess = switch_hopf_branch(prob, hopf, normal_form=nf, amplitude=0.05)
    ts = colloc.stage_times()
    tau_src = np.linspace(0.0, 1.0, guess.orbit.shape[0], endpoint=False)
    tau_ext = np.append(tau_src, 1.0)
    orbit_ext = np.vstack([guess.orbit, guess.orbit[0:1]])
    u_init = np.column_stack([np.interp(ts, tau_ext, orbit_ext[:, j]) for j in range(2)])
    U0 = colloc.pack_orbit(u_init, guess.T)
    colloc.params["I"] = guess.p

    branch = continue_periodic_orbit(colloc, U0=U0, ds=0.05, max_steps=4)

    diagram = BifurcationDiagram()
    diagram.parameter_name = "I"
    diagram.norm_name = "amplitude"
    for pt in branch.points:
        sol = Solution()
        sol.p = pt.p
        sol.norm = pt.norm
        sol.observables = {"period": pt.T}
        diagram.active_branch.add_solution_point(sol)

    if save_path is not None:
        save_diagram(diagram, save_path, include_states=False)

    return {
        "hopf_I": hopf.p,
        "hopf_omega": hopf.omega,
        "first_lyapunov": nf.l1,
        "n_cycle_points": len(branch.points),
        "last_period": branch.points[-1].T,
    }


if __name__ == "__main__":
    res = run_demo()
    print(f"FHN Hopf at I = {res['hopf_I']:.6f}, omega = {res['hopf_omega']:.6f}, l1 = {res['first_lyapunov']:.6f}")
    print(f"Continued {res['n_cycle_points']} PO points, last period = {res['last_period']:.4f}")
