"""Sociable unit tests for the Problem class."""

from pathlib import Path
from typing import Any, cast

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from bice.core.equation import Equation
from bice.core.problem import Problem
from bice.core.solution import Solution
from bice.core.solvers import MyNewtonSolver
from bice.core.types import Array, ArrayLike, Shape


class SimpleLinearEquation(Equation):
    """du/dt = a * u + b"""

    def __init__(self, a: float = -1.0, b: float = 1.0, shape: Shape = (1,)) -> None:
        super().__init__(shape=shape)
        self.a = a
        self.b = b

    def rhs(self, u: Array) -> Array:
        return self.a * u + self.b

    def jacobian(self, u: Array) -> Array:
        return np.asarray([[self.a]])


def test_problem_initialization() -> None:
    """Test that a Problem initializes with default components."""
    prob = Problem()
    assert prob.eq is None
    assert prob.time == 0.0
    assert prob.time_stepper is not None
    assert prob.newton_solver is not None
    assert prob.history is not None


def test_problem_add_remove_equation() -> None:
    """Test adding and removing equations to/from a Problem."""
    prob = Problem()
    eq1 = SimpleLinearEquation(a=-1.0, b=1.0, shape=(2,))

    prob.add_equation(eq1)
    assert prob.eq is eq1
    assert prob.ndofs == 2

    eq2 = SimpleLinearEquation(a=-2.0, b=0.0, shape=(3,))
    prob.add_equation(eq2)
    # Adding a second equation should wrap them in an EquationGroup
    from bice.core.equation import EquationGroup

    assert isinstance(prob.eq, EquationGroup)
    assert prob.ndofs == 5

    prob.remove_equation(eq1)
    # After removing one, if only one is left, it might still be a group or just the remaining eq
    # Based on problem.py implementation, it calls eq.remove_equation(eq) if it's a group.
    assert eq1 not in prob.list_equations()
    assert prob.ndofs == 3

    prob.remove_equation(eq2)
    assert prob.eq is None
    assert prob.ndofs == 0


def test_problem_u_property() -> None:
    """Test the u getter and setter."""
    prob = Problem()
    eq = SimpleLinearEquation(shape=(2,))
    prob.add_equation(eq)

    new_u: ArrayLike = np.array([1.5, 2.5])
    prob.u = new_u
    np.testing.assert_allclose(cast(np.ndarray, prob.u), cast(np.ndarray, new_u))
    np.testing.assert_allclose(cast(np.ndarray, eq.u), cast(np.ndarray, new_u))


def test_problem_time_step() -> None:
    """Test performing a time step."""
    prob = Problem()
    eq = SimpleLinearEquation(a=-1.0, b=0.0, shape=(1,))
    prob.add_equation(eq)
    prob.u = np.array([1.0])

    initial_u = prob.u.copy()
    prob.time_step()

    # After one step of RK4 (default) for du/dt = -u, u should decrease
    assert prob.u[0] < initial_u[0]
    assert prob.time > 0


def test_problem_newton_solve() -> None:
    """Test solving for steady state using Newton's method."""
    prob = Problem()
    # du/dt = -u + 2 => steady state at u = 2
    eq = SimpleLinearEquation(a=-1.0, b=2.0, shape=(1,))
    prob.add_equation(eq)
    prob.newton_solver = cast(Any, MyNewtonSolver())
    prob.u = np.array([0.0])

    prob.newton_solve()
    np.testing.assert_allclose(prob.u, [2.0], atol=1e-5)


def test_problem_history() -> None:
    """Test that history is updated during time steps."""
    prob = Problem()
    eq = SimpleLinearEquation(shape=(1,))
    prob.add_equation(eq)
    prob.u = np.array([1.0])

    assert prob.history.length == 0
    prob.time_step()
    assert prob.history.length == 1
    # history.u(0) should return the u *before* the last update call in time_step
    # actually update() is called at the BEGINNING of time_step()
    # So history.u(0) is the state before step() was called.
    np.testing.assert_allclose(prob.history.u(0), [1.0])


def test_problem_continuation_no_false_bifurcations() -> None:
    """Test that continuation doesn't find bifurcations on a stable linear branch."""
    prob = Problem()
    eq = SimpleLinearEquation(a=-1.0, b=0.0, shape=(1,))
    prob.add_equation(eq)
    prob.u = np.array([0.0])
    eq.p = 0.0
    prob.continuation_parameter = (eq, "p")
    prob.settings.neigs = 1
    # Very small tolerance to see if noise triggers it (though this test eq is perfect)
    prob.settings.eigval_zero_tolerance = 1e-12

    # Perform 5 steps
    for i in range(5):
        prob.continuation_step()
        sol = prob.bifurcation_diagram.current_solution()
        assert not sol.is_bifurcation(), f"False bifurcation at step {i + 1}: type={sol.bifurcation_type()}"
        assert sol.nunstable_eigenvalues == 0


class PitchforkEquation(Equation):
    """du/dt = r * u - u^3: supercritical pitchfork bifurcation at r = 0."""

    def __init__(self, r: float = -0.3) -> None:
        super().__init__(shape=(1,))
        self.r = r
        self.u = np.array([0.0])

    def rhs(self, u: Array) -> Array:
        return self.r * u - u**3

    def jacobian(self, u: Array) -> Array:
        return np.asarray([[self.r - 3.0 * u[0] ** 2]])


def test_problem_edge_cases_and_history() -> None:
    """Test empty Problem properties, add/remove errors, ProblemHistory type switching, and indexing."""
    prob = Problem()
    assert prob.ndofs == 0
    assert prob.u.size == 0
    assert prob.list_equations() == []

    eq = SimpleLinearEquation(a=-1.0, b=0.0, shape=(1,))
    with pytest.raises(ValueError):
        prob.remove_equation(eq)

    prob.add_equation(eq)
    with pytest.raises(ValueError):
        prob.add_equation(eq)

    # Verbose logging & adapt
    prob.settings.verbose = True
    prob.log("test message")
    prob.adapt()

    # History: time step -> continuation step clears time history
    prob.u = np.array([1.0])
    prob.time_step()
    assert prob.history.type == "time"
    assert prob.history.length == 1
    assert prob.history.time(0) == pytest.approx(0.0)
    assert prob.history.step_size(0) == pytest.approx(prob.time_stepper.dt)
    with pytest.raises(IndexError):
        prob.history.u(5)
    with pytest.raises(IndexError):
        prob.history.time(5)
    with pytest.raises(IndexError):
        prob.history.step_size(5)

    eq.p = 0.0  # type: ignore[attr-defined]
    prob.continuation_parameter = (eq, "p")
    prob.settings.neigs = 0
    prob.continuation_step()
    assert prob.history.type == "continuation"
    assert prob.history.length == 1
    assert prob.history.continuation_parameter(0) == pytest.approx(0.0)

    # Switching continuation parameter starts a fresh BifurcationDiagram
    eq.q = 1.0  # type: ignore[attr-defined]
    prob.continuation_parameter = (eq, "q")
    prob.continuation_step()
    assert prob.bifurcation_diagram.parameter_name == "q"


def test_problem_save_and_load_roundtrip(tmp_path: Path) -> None:
    """Verify Problem.save() and Problem.load() work with dict, Solution, and .npz files."""
    prob = Problem()
    eq = PitchforkEquation(r=0.42)
    prob.add_equation(eq)
    prob.u = np.array([np.sqrt(0.42)])
    prob.time = 3.5
    prob.continuation_parameter = (eq, "r")

    npz_path = tmp_path / "state.npz"
    saved_dict = prob.save(str(npz_path))
    sol = Solution(prob)

    # Mutate and restore from dict
    prob.u = np.array([0.0])
    prob.time = 0.0
    prob.set_continuation_parameter(-1.0)
    prob.load(saved_dict)
    np.testing.assert_allclose(prob.u, [np.sqrt(0.42)])
    assert prob.time == pytest.approx(3.5)
    assert prob.get_continuation_parameter() == pytest.approx(0.42)

    # Mutate and restore from Solution
    prob.u = np.array([0.0])
    prob.load(sol)
    np.testing.assert_allclose(prob.u, [np.sqrt(0.42)])

    # Mutate and restore from .npz file
    prob.u = np.array([0.0])
    prob.set_continuation_parameter(-2.0)
    prob.load(str(npz_path))
    np.testing.assert_allclose(prob.u, [np.sqrt(0.42)])
    assert prob.get_continuation_parameter() == pytest.approx(0.42)


def test_problem_locate_bifurcation_switch_branch_and_generate_diagram() -> None:
    """Verify locate_bifurcation, always_locate_bifurcations, switch_branch, and generate_bifurcation_diagram."""
    prob = Problem()
    eq = PitchforkEquation(r=-0.25)
    prob.add_equation(eq)
    prob.continuation_parameter = (eq, "r")
    prob.settings.neigs = None  # direct solver for 1D
    prob.settings.always_locate_bifurcations = True
    prob.continuation_stepper.ds = 0.1
    prob.continuation_stepper.adapt_stepsize = False

    # Step across r = 0 where trivial branch loses stability
    for _ in range(6):
        prob.continuation_step()

    bifs = prob.bifurcation_diagram.active_branch.bifurcations()
    assert len(bifs) == 1
    assert bifs[0].p == pytest.approx(0.0, abs=1e-3)

    # Load bifurcation point and switch off the trivial branch u = 0
    prob.load(bifs[0])
    prob.solve_eigenproblem()
    switched = prob.switch_branch(amplitude=1e-2, locate=False)
    assert switched
    assert float(np.linalg.norm(prob.u)) > 0.0
    assert len(prob.bifurcation_diagram.branches) == 2

    # Also test generate_bifurcation_diagram bounded by parameter_lims and max_steps
    prob2 = Problem()
    eq2 = PitchforkEquation(r=-0.25)
    prob2.add_equation(eq2)
    prob2.continuation_parameter = (eq2, "r")
    prob2.settings.neigs = None
    prob2.continuation_stepper.ds = 0.1
    prob2.continuation_stepper.adapt_stepsize = False
    prob2.generate_bifurcation_diagram(
        parameter_lims=(-0.5, 0.35),
        norm_lims=(-10.0, 10.0),
        max_recursion=1,
        max_steps=10,
        detect_circular_branches=False,
    )
    assert len(prob2.bifurcation_diagram.branches) >= 2


def test_problem_plot_headless_agg() -> None:
    """Verify Problem.plot() renders without error onto Matplotlib Agg axes."""
    prob = Problem()
    eq = PitchforkEquation(r=-0.1)
    prob.add_equation(eq)
    prob.continuation_parameter = (eq, "r")
    prob.settings.neigs = None
    prob.continuation_stepper.ds = 0.05
    prob.continuation_step()
    prob.continuation_step()

    fig, axes = plt.subplots(2, 2)
    prob.plot(axes)
    plt.close(fig)
