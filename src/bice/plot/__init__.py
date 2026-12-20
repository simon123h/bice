"""Optional Matplotlib visualization helpers for ``bice``.

Requires the ``bice[plot]`` extra (``matplotlib``). Keeping plotting in this
dedicated subpackage allows ``bice.core`` and ``bice.continuation`` to remain
strictly headless.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from bice.core.types import Array, Axes


def plot_equation(eq: Any, ax: Axes) -> None:
    """
    Plot an equation's current state into a Matplotlib ``Axes``.

    Parameters
    ----------
    eq
        The equation instance to plot.
    ax
        The Matplotlib axes to plot into.
    """
    if hasattr(eq, "x"):
        x = getattr(eq, "x")
    else:
        x = [np.arange(eq.shape[-1])]

    if len(x) == 1:
        ax.set_xlabel("x")
        ax.set_ylabel("solution u(x,t)")
        if len(eq.shape) == 1:
            ax.plot(x[0], eq.u)
        else:
            for n in range(eq.shape[0]):
                ax.plot(x[0], eq.u[n])
    elif len(x) == 2:
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        mx, my = np.meshgrid(x[0], x[1])
        u = eq.u.reshape((x[0].size, x[1].size))
        ax.pcolormesh(mx, my, u)


def plot_diagram(diagram: Any, ax: Axes) -> None:
    """
    Plot a :class:`~bice.core.solution.BifurcationDiagram` onto a Matplotlib ``Axes``.

    Parameters
    ----------
    diagram
        The bifurcation diagram to render.
    ax
        The Matplotlib axes to plot onto.
    """
    if diagram.xlim is not None:
        ax.set_xlim(diagram.xlim)
    if diagram.ylim is not None:
        ax.set_ylim(diagram.ylim)
    for branch in diagram.branches:
        p, norm = branch.data()
        ax.plot(p, norm, linewidth=0.7, color="C0")
        p, norm = branch.data(only="stable")
        ax.plot(p, norm, linewidth=1.8, color="C0")
        p, norm = branch.data(only="bifurcations")
        ax.plot(p, norm, "*", color="C2")
        for bif in branch.bifurcations():
            s = bif.bifurcation_type()
            ax.annotate(" " + s, (bif.p, bif.norm))
    ax.plot(np.nan, np.nan, "*", color="C2", label="bifurcations")
    ax.set_xlabel(diagram.parameter_name if diagram.parameter_name else "parameter")
    ax.set_ylabel(diagram.norm_name)
    ax.legend()


def plot_problem(
    problem: Any,
    sol_ax: Axes | Array | None = None,
    bifdiag_ax: Axes | None = None,
    eigvec_ax: Axes | None = None,
    eigval_ax: Axes | None = None,
) -> None:
    """
    Plot a :class:`~bice.core.problem.Problem`'s state, diagram, eigenvalues, and eigenmodes.

    Parameters
    ----------
    problem
        The problem instance to plot.
    sol_ax
        Axes (or ndarray of axes) for plotting the solution.
    bifdiag_ax
        Axes for plotting the bifurcation diagram.
    eigvec_ax
        Axes for plotting the leading eigenvector.
    eigval_ax
        Axes for plotting the eigenvalue spectrum.
    """
    if all(ax is None for ax in [sol_ax, bifdiag_ax, eigval_ax, eigvec_ax]):
        print("Warning: no axes passed to plot_problem(<axes>). Plotting nothing.")
    if isinstance(sol_ax, np.ndarray):
        plot_problem(problem, *sol_ax.flatten())
        return

    if sol_ax is not None:
        sol_ax.clear()
        for eq in problem.list_equations():
            plot_equation(eq, sol_ax)

    if bifdiag_ax is not None:
        bifdiag_ax.clear()
        bifdiag_ax.plot(
            problem.get_continuation_parameter(),
            problem.norm(),
            "x",
            label="current point",
            color="black",
        )
        plot_diagram(problem.bifurcation_diagram, bifdiag_ax)

    if eigval_ax is not None:
        eigval_ax.clear()
        if problem.eigen_solver.latest_eigenvalues is not None:
            ev_re = np.real(problem.eigen_solver.latest_eigenvalues)
            ev_re_n = np.ma.masked_where(ev_re > problem.settings.eigval_zero_tolerance, ev_re)
            ev_re_p = np.ma.masked_where(ev_re <= problem.settings.eigval_zero_tolerance, ev_re)
            ev_is_imag = np.ma.masked_where(
                np.abs(np.imag(problem.eigen_solver.latest_eigenvalues)) <= problem.settings.eigval_zero_tolerance,
                ev_re,
            )
            eigval_ax.plot(ev_re_n, "o", color="C0", label="Re < 0")
            eigval_ax.plot(ev_re_p, "o", color="C1", label="Re > 0")
            eigval_ax.plot(ev_is_imag, "x", color="black", label="complex", alpha=0.6)
            eigval_ax.axhline(0, color="gray")
            eigval_ax.legend()
            eigval_ax.set_ylabel("eigenvalues")

        if eigvec_ax is not None:
            eigvec_ax.clear()
            if problem.eigen_solver.latest_eigenvectors is not None:
                ev = problem.eigen_solver.latest_eigenvectors[0]
                sign = np.sign(ev.real.dot(problem.u))
                ev = ev * (sign if sign != 0 else 1)
                u_old = problem.u.copy()
                problem.u = ev.real if not np.iscomplexobj(problem.u) else ev
                for eq in problem.list_equations():
                    plot_equation(eq, eigvec_ax)
                    eigvec_ax.set_ylabel("first eigenvector")
                problem.u = u_old


def plot_time_periodic_orbit(handler: Any, ax: Axes) -> None:
    """
    Plot a :class:`~bice.continuation.timeperiodic.TimePeriodicOrbitHandler` across time.

    Parameters
    ----------
    handler
        The time-periodic orbit handler to render.
    ax
        The Matplotlib axes to plot onto.
    """
    import matplotlib.pyplot as plt
    from cycler import cycler

    orbit = handler.u_orbit()
    num_plots = min(40, handler.Nt)
    cmap = plt.get_cmap("viridis")
    ax.set_prop_cycle(cycler("color", cmap(np.linspace(0, 1, num_plots))))
    step = max(1, handler.Nt // num_plots)
    for i in range(0, handler.Nt, step):
        handler.ref_eq.u = orbit[i]
        plot_equation(handler.ref_eq, ax)


def live_plot_callback(problem: Any, ax: Any) -> None:
    """Update an interactive Matplotlib figure during ``generate_bifurcation_diagram``."""
    import matplotlib.pyplot as plt

    plt.ion()
    plot_problem(problem, ax)
    plt.show(block=False)
    plt.pause(0.0001)


__all__ = [
    "plot_equation",
    "plot_diagram",
    "plot_problem",
    "plot_time_periodic_orbit",
    "live_plot_callback",
]
