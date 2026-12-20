"""
Headless demo: matrix-free Krylov continuation, observables, and event hooks.

Demonstrates using ``KrylovLinearSolver``, ``KrylovBorderedLinearSolver``,
``EigenSolver`` with a ``LinearOperator``, ``ObservableRecorder``,
``EventEmitter``, and pickle-free ``save_diagram`` on a 1D Bratu-Gelfand BVP
discretized with an external ``scipy.sparse`` Laplacian.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from bice import (
    BifurcationDiagram,
    ContinuationEvent,
    EigenSolver,
    EventEmitter,
    KrylovBorderedLinearSolver,
    KrylovLinearSolver,
    ObservableRecorder,
    Solution,
    save_diagram,
)
from bice.core.types import Array


def run_demo(n: int = 32, save_path: str | Path | None = None) -> dict[str, Any]:
    """Run a matrix-free Newton-Krylov + bordered solve + event/observable demo."""
    dx = 1.0 / (n + 1)
    main = -2.0 * np.ones(n)
    off = np.ones(n - 1)
    L = sp.diags([off, main, off], offsets=[-1, 0, 1], format="csr") / (dx * dx)

    def rhs(u: Array, lam: float) -> Array:
        return np.asarray(L.dot(u) + lam * np.exp(u), dtype=np.float64)

    def jac_op(u: Array, lam: float) -> spla.LinearOperator:
        exp_u = lam * np.exp(u)
        return spla.LinearOperator(
            shape=(n, n),
            matvec=lambda v: np.asarray(L.dot(v) + exp_u * v, dtype=np.float64),
            dtype=np.float64,
        )

    recorder = ObservableRecorder(
        {
            "max_u": lambda state: float(np.max(state["u"])),
            "l2_norm": lambda state: float(np.linalg.norm(state["u"]) * np.sqrt(dx)),
        }
    )
    events: list[ContinuationEvent] = []
    emitter = EventEmitter()
    emitter.on("step", events.append)

    krylov = KrylovLinearSolver(method="gmres", rtol=1e-10)
    bordered = KrylovBorderedLinearSolver(method="gmres", rtol=1e-10)
    eigensolver = EigenSolver()

    diagram = BifurcationDiagram()
    diagram.parameter_name = "lambda"
    diagram.norm_name = "max_u"

    u = np.zeros(n, dtype=np.float64)
    for step, lam in enumerate([0.5, 1.0, 2.0]):
        # Matrix-free Newton-Krylov solve at fixed lambda
        for _ in range(15):
            r = rhs(u, lam)
            if float(np.max(np.abs(r))) < 1e-9:
                break
            J_op = jac_op(u, lam)
            inv_diag = 1.0 / (L.diagonal() + lam * np.exp(u))
            M = spla.LinearOperator(shape=(n, n), matvec=lambda v, d=inv_diag: d * v, dtype=np.float64)
            u = u - krylov.solve(J_op, r, preconditioner=M)

        obs = recorder.record({"u": u})
        sol = Solution()
        sol.p = lam
        sol.norm = obs["max_u"]
        sol.observables = obs
        sol.data = {"u": u.copy()}
        diagram.active_branch.add_solution_point(sol)

        emitter.emit(
            ContinuationEvent(
                kind="step",
                step=step,
                parameter=lam,
                norm=obs["max_u"],
                branch_id=diagram.active_branch.id,
                observables=obs,
            )
        )

    # Check tangent solve with KrylovBorderedLinearSolver and rightmost eigenvalue via LinearOperator
    lam_last = 2.0
    J_op = jac_op(u, lam_last)
    b = np.exp(u)
    c = np.zeros(n, dtype=np.float64)
    x_tan, y_tan = bordered.solve(J_op, b, c, 1.0, np.zeros(n, dtype=np.float64), 1.0)
    evals, _ = eigensolver.solve(J_op, k=2)

    if save_path is not None:
        save_diagram(diagram, save_path, include_states=True)

    return {
        "n_steps": len(events),
        "max_u_at_2": float(np.max(u)),
        "tangent_y": y_tan,
        "tangent_norm": float(np.linalg.norm(x_tan)),
        "rightmost_eig": float(np.max(evals.real)),
    }


if __name__ == "__main__":
    res = run_demo()
    print(f"Completed {res['n_steps']} matrix-free steps; max(u)@lambda=2.0 = {res['max_u_at_2']:.6f}")
    print(f"Rightmost eigenvalue = {res['rightmost_eig']:.6f}")
