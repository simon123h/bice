"""
Headless demo: Lorenz subcritical Hopf bifurcation benchmark.

For ``sigma = 10``, ``beta = 8/3``, the symmetric nontrivial equilibria undergo a
subcritical Hopf bifurcation at the exact analytical Rayleigh number:

    r_H = sigma * (sigma + beta + 3) / (sigma - beta - 1) = 470 / 19 ≈ 24.736842

with exact frequency:

    omega_H = sqrt(2 * sigma * beta * (sigma + 1) / (sigma - beta - 1)) ≈ 9.62453

and positive first Lyapunov coefficient (``l1 > 0``, subcritical).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from bice import ContinuationProblem, ParameterSet
from bice.continuation import compute_hopf_normal_form, locate_hopf
from bice.core.types import Array


def lorenz_rhs(u: Array, params: ParameterSet) -> Array:
    """Lorenz system ODE right-hand side."""
    x, y, z = float(u[0]), float(u[1]), float(u[2])
    sigma = float(params["sigma"])
    r = float(params["r"])
    beta = float(params["beta"])
    return np.array(
        [
            sigma * (y - x),
            x * (r - z) - y,
            x * y - beta * z,
        ],
        dtype=np.float64,
    )


def run_demo() -> dict[str, Any]:
    """Locate the Lorenz Hopf bifurcation and verify its analytical location and subcriticality."""
    sigma = 10.0
    beta = 8.0 / 3.0
    r_exact = sigma * (sigma + beta + 3.0) / (sigma - beta - 1.0)
    r0 = 24.0
    c0 = np.sqrt(beta * (r0 - 1.0))
    u0 = np.array([c0, c0, r0 - 1.0], dtype=np.float64)

    params = ParameterSet(sigma=sigma, r=r0, beta=beta)
    prob = ContinuationProblem(F=lorenz_rhs, u0=u0, params=params, param="r")

    hopf = locate_hopf(prob, u0=u0, p0=r0)
    nf = compute_hopf_normal_form(prob, hopf)

    return {
        "r_hopf": hopf.p,
        "r_exact": r_exact,
        "omega": hopf.omega,
        "first_lyapunov": nf.l1,
    }


if __name__ == "__main__":
    res = run_demo()
    print(f"Lorenz Hopf: r = {res['r_hopf']:.6f} (exact {res['r_exact']:.6f})")
    print(f"omega = {res['omega']:.6f}, l1 = {res['first_lyapunov']:.6f} (subcritical={res['first_lyapunov'] > 0})")
