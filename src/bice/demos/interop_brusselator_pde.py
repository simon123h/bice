"""
Headless interoperability demo: 1D Brusselator PDE with external scipy.sparse operator.

Demonstrates:
- Wrapping an external ``scipy.sparse`` discretization with ``ContinuationProblem``
- Graph-colored sparse FD Jacobians via ``sparsity=...``
- Hopf localization, normal form (``l1``), and 2-parameter Hopf curve continuation
- ``ObservableRecorder``, ``EventEmitter``, and pickle-free ``save_diagram``
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp

from bice import (
    BifurcationDiagram,
    ContinuationEvent,
    ContinuationProblem,
    EventEmitter,
    ObservableRecorder,
    ParameterSet,
    Solution,
    save_diagram,
)
from bice.continuation import compute_hopf_normal_form, continue_hopf_curve, locate_hopf
from bice.core.types import Array


def build_brusselator_problem(
    n: int = 16,
    Du: float = 0.01,
    Dv: float = 0.02,
    a: float = 2.0,
    b: float = 4.5,
) -> ContinuationProblem:
    """Create a 1D Brusselator PDE ContinuationProblem using external scipy.sparse matrices."""
    dx = 1.0 / (n + 1)
    main = -2.0 * np.ones(n)
    off = np.ones(n - 1)
    L1d = sp.diags([off, main, off], offsets=[-1, 0, 1], format="csr") / (dx * dx)
    sparsity = sp.bmat([[L1d, sp.eye(n)], [sp.eye(n), L1d]], format="csr")

    def brusselator_rhs(w: Array, p: ParameterSet) -> Array:
        u = w[:n]
        v = w[n:]
        a_val = float(p["a"])
        b_val = float(p["b"])
        du = Du * L1d.dot(u - a_val) + a_val - (b_val + 1.0) * u + u**2 * v
        dv = Dv * L1d.dot(v - b_val / a_val) + b_val * u - u**2 * v
        return np.concatenate([du, dv])

    u0 = np.concatenate([np.full(n, a), np.full(n, b / a)])
    return ContinuationProblem(
        F=brusselator_rhs,
        u0=u0,
        params=ParameterSet(a=a, b=b),
        param="b",
        sparsity=sparsity,
    )


def run_demo(save_path: str | Path | None = None) -> dict[str, Any]:
    """Run the 1D Brusselator external-sparse Hopf and 2-parameter continuation demo."""
    prob = build_brusselator_problem()
    hopf = locate_hopf(prob, u0=prob.u, p0=4.8)
    nf = compute_hopf_normal_form(prob, hopf)

    branch = continue_hopf_curve(prob, hp=hopf, param1="b", param2="a", ds=0.1, max_steps=4)

    recorder = ObservableRecorder(
        {
            "omega": lambda pt: float(pt.omega),
            "a": lambda pt: float(pt.p2),
        }
    )
    events: list[ContinuationEvent] = []
    emitter = EventEmitter()
    emitter.on("step", events.append)

    diagram = BifurcationDiagram()
    diagram.parameter_name = "b"
    diagram.norm_name = "omega"
    for idx, pt in enumerate(branch.points):
        obs = recorder.record(pt)
        sol = Solution()
        sol.p = pt.p1
        sol.norm = pt.omega
        sol.observables = obs
        diagram.active_branch.add_solution_point(sol)
        emitter.emit(
            ContinuationEvent(
                kind="step",
                step=idx,
                parameter=pt.p1,
                norm=pt.omega,
                branch_id=diagram.active_branch.id,
                observables=obs,
            )
        )

    if save_path is not None:
        save_diagram(diagram, save_path, include_states=False)

    return {
        "hopf_b": hopf.p,
        "hopf_omega": hopf.omega,
        "first_lyapunov": nf.l1,
        "n_curve_points": len(branch.points),
        "n_events": len(events),
    }


if __name__ == "__main__":
    res = run_demo()
    print(f"Brusselator 1D Hopf: b = {res['hopf_b']:.4f}, omega = {res['hopf_omega']:.4f}, l1 = {res['first_lyapunov']:.4f}")
    print(f"Continued {res['n_curve_points']} points on (b, a) Hopf curve")
