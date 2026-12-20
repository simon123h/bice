"""
Interoperability demo: Hopf continuation & multiple shooting with SciPy.

Demonstrates using ``bice``'s decoupled ``ContinuationProblem`` alongside
``ScipyIntegrator`` (wrapping ``scipy.integrate.solve_ivp``) on the
Stuart-Landau oscillator without subclassing ``Equation`` or ``Problem``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from bice import ContinuationProblem, ParameterSet
from bice.continuation import (
    MultipleShootingProblem,
    ScipyIntegrator,
    compute_hopf_normal_form,
    locate_hopf,
)
from bice.core.types import Array


def stuart_landau_rhs(u: Array, params: ParameterSet) -> Array:
    """Supercritical Stuart-Landau oscillator with Hopf bifurcation at mu = 0."""
    x, y = float(u[0]), float(u[1])
    mu = float(params["mu"])
    omega = float(params["omega"])
    r2 = x * x + y * y
    return np.array(
        [
            mu * x - omega * y - r2 * x,
            omega * x + mu * y - r2 * y,
        ],
        dtype=np.float64,
    )


def run_demo() -> dict[str, Any]:
    """Run the headless Stuart-Landau Hopf + multiple-shooting continuation demo."""
    params = ParameterSet(mu=-0.2, omega=1.5)
    prob = ContinuationProblem(
        F=stuart_landau_rhs,
        u0=np.array([0.0, 0.0]),
        params=params,
        param="mu",
    )

    # 1. Localize the Hopf bifurcation at mu = 0
    hopf = locate_hopf(prob, u0=np.array([0.0, 0.0]), p0=-0.2, omega0=1.5)
    nf = compute_hopf_normal_form(prob, hopf)

    # 2. Continue the emerging periodic orbit via MultipleShootingProblem + ScipyIntegrator
    mu_po = 0.25
    r_exact = np.sqrt(mu_po)
    T_exact = 2.0 * np.pi / float(params["omega"])
    po_params = ParameterSet(mu=mu_po, omega=1.5)
    shooting = MultipleShootingProblem(
        F=stuart_landau_rhs,
        N=2,
        params=po_params,
        param="mu",
        M=4,
        integrator=ScipyIntegrator(method="DOP853", rtol=1e-9, atol=1e-11),
    )
    U0 = shooting.pack_sections(np.array([r_exact, 0.0]), T_exact)
    po_prob = shooting.to_continuation_problem(U0)
    po_prob.newton_solve()
    po_prob.continuation_stepper.ds = 0.05
    po_prob.continuation_step()

    sections, period = shooting.unpack_sections(po_prob.u)
    multipliers = shooting.floquet_multipliers(po_prob.u, params=po_prob.params)

    return {
        "hopf_mu": hopf.p,
        "hopf_omega": hopf.omega,
        "first_lyapunov": nf.l1,
        "po_mu": po_prob.get_continuation_parameter(),
        "po_period": period,
        "po_radius": float(np.linalg.norm(sections[0])),
        "floquet_multipliers": multipliers,
    }


if __name__ == "__main__":
    results = run_demo()
    print(f"Hopf at mu = {results['hopf_mu']:.6e}, omega = {results['hopf_omega']:.6f}")
    print(f"First Lyapunov coefficient l1 = {results['first_lyapunov']:.6f}")
    print(f"Continued PO at mu = {results['po_mu']:.4f}, r = {results['po_radius']:.4f}, T = {results['po_period']:.4f}")
