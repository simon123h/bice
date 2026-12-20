"""Unit tests for headless dependency removal, Fornberg weights, and bice.plot deprecation shims."""

from __future__ import annotations

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from bice import BifurcationDiagram, Equation, Problem, Solution
from bice.core.derivatives import fornberg_weights
from bice.plot import plot_diagram, plot_equation, plot_problem


def test_fornberg_weights_exact_on_nonuniform_grid() -> None:
    """Verify fornberg_weights produces exact derivatives for polynomials on non-uniform grids."""
    x = np.array([-0.3, -0.1, 0.0, 0.2, 0.55])
    # Exact 1st derivative of f(x) = x^3 - 2x^2 + 0.5x + 1 at x0 = 0.0 is 0.5
    w1 = fornberg_weights(x, x0=0.0, n=1)
    f = x**3 - 2.0 * x**2 + 0.5 * x + 1.0
    assert float(np.dot(w1, f)) == pytest.approx(0.5, abs=1e-12)

    # Exact 2nd derivative of f(x) at x0 = 0.1 is 6*0.1 - 4 = -3.4
    w2 = fornberg_weights(x, x0=0.1, n=2)
    assert float(np.dot(w2, f)) == pytest.approx(-3.4, abs=1e-12)

    with pytest.raises(ValueError, match="Derivative order"):
        fornberg_weights(x, x0=0.0, n=10)


def test_bice_plot_and_deprecated_wrappers() -> None:
    """Verify bice.plot renders cleanly and legacy .plot() methods emit DeprecationWarning."""
    eq = Equation(shape=(10,))
    eq.u = np.sin(np.linspace(0.0, np.pi, 10))
    eq.p = 1.0  # type: ignore[attr-defined]
    prob = Problem()
    prob.add_equation(eq)
    prob.continuation_parameter = (eq, "p")
    sol = Solution(prob)
    sol.p = 1.0
    sol.norm = float(np.linalg.norm(eq.u))
    prob.bifurcation_diagram.active_branch.add_solution_point(sol)

    fig, axes = plt.subplots(2, 2)
    try:
        plot_equation(eq, axes[0, 0])
        plot_diagram(prob.bifurcation_diagram, axes[0, 1])
        plot_problem(prob, sol_ax=axes[1, 0], bifdiag_ax=axes[1, 1])

        with pytest.warns(DeprecationWarning, match="Equation.plot"):
            eq.plot(axes[0, 0])
        with pytest.warns(DeprecationWarning, match="BifurcationDiagram.plot"):
            BifurcationDiagram().plot(axes[0, 1])
        with pytest.warns(DeprecationWarning, match="Problem.plot"):
            prob.plot(sol_ax=axes[1, 0], bifdiag_ax=axes[1, 1])
    finally:
        plt.close(fig)
