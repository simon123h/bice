"""Architecture boundary tests using pytest-archon.

Enforces clean separation between the headless continuation core,
discretization/time-stepping modules, and demos (ADR 005 & ADR 006).
"""

from pytest_archon import archrule


def test_core_primitives_are_acyclic() -> None:
    """Ensure low-level core modules never depend on higher-level packages or pyplot."""
    (
        archrule("core-primitives-are-acyclic")
        .match(
            "bice.core.types",
            "bice.core.profiling",
            "bice.core.derivatives",
            "bice.core.solvers",
        )
        .should_not_import(
            "bice.continuation*",
            "bice.pde*",
            "bice.time_steppers*",
            "bice.measure*",
            "bice.demos*",
            "matplotlib.pyplot",
        )
        .check("bice")
    )


def test_continuation_problem_does_not_import_pde_measure_or_demos() -> None:
    """Ensure ContinuationProblem never depends on PDE discretizations, measures, or demos."""
    (
        archrule("decoupled-continuation-problem")
        .match("bice.core.continuation_problem")
        .should_not_import(
            "bice.pde*",
            "bice.measure*",
            "bice.demos*",
        )
        .check("bice")
    )


def test_core_does_not_import_pde_measure_or_demos() -> None:
    """Ensure bice.core never depends on PDE discretizations, Lyapunov measures, or demos."""
    (
        archrule("core-independent-of-pde-and-demos")
        .match("bice.core*")
        .should_not_import(
            "bice.pde*",
            "bice.measure*",
            "bice.demos*",
        )
        .check("bice")
    )


def test_continuation_does_not_import_measure_or_demos() -> None:
    """Ensure bice.continuation never depends on Lyapunov measures or demos."""
    (
        archrule("continuation-independent-of-measure-and-demos")
        .match("bice.continuation*")
        .should_not_import(
            "bice.measure*",
            "bice.demos*",
        )
        .check("bice")
    )


def test_pde_and_time_steppers_are_mutually_decoupled() -> None:
    """Ensure spatial discretizations and time steppers do not depend on each other or demos."""
    (archrule("pde-decoupled-from-time-steppers").match("bice.pde*").should_not_import("bice.time_steppers*", "bice.demos*").check("bice"))
    (archrule("time-steppers-decoupled-from-pde").match("bice.time_steppers*").should_not_import("bice.pde*", "bice.demos*").check("bice"))


def test_measure_does_not_import_pde_or_demos() -> None:
    """Ensure bice.measure never depends on PDE discretizations or demos."""
    (archrule("measure-independent-of-pde-and-demos").match("bice.measure*").should_not_import("bice.pde*", "bice.demos*").check("bice"))


def test_core_and_continuation_have_no_pde_or_numdifftools_deps() -> None:
    """Ensure core and continuation never import findiff or numdifftools (and stay runtime-headless)."""
    (
        archrule("headless-core-and-continuation-deps")
        .match("bice.core*", "bice.continuation*")
        .should_not_import("findiff*", "numdifftools*")
        .check("bice")
    )


def test_plot_subpackage_does_not_import_pde_or_demos() -> None:
    """Ensure optional bice.plot stays decoupled from PDE discretizations and demos."""
    (archrule("plot-decoupled-from-pde-and-demos").match("bice.plot*").should_not_import("bice.pde*", "bice.demos*").check("bice"))
