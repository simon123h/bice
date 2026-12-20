"""
BICE: Bifurcation Continuation Engine.

A numerical path continuation and bifurcation analysis package written in Python.
It provides tools for tracking branches of solutions to nonlinear algebraic
equations, identifying bifurcation points, and performing time-stepping for
evolutionary PDEs.
"""

from . import time_steppers
from .core import (
    BifurcationDiagram,
    BorderedLinearSolver,
    Branch,
    CheckpointPolicy,
    ContinuationEvent,
    ContinuationProblem,
    ContinuationProblemProtocol,
    DirectBorderedLinearSolver,
    EigenSolver,
    Equation,
    EquationGroup,
    EventEmitter,
    KellerBorderedLinearSolver,
    KrylovBorderedLinearSolver,
    KrylovLinearSolver,
    MyNewtonSolver,
    NewtonSolver,
    ObservableRecorder,
    ParameterLens,
    ParameterSet,
    Problem,
    Profiler,
    Solution,
    available_sparse_backends,
    load_diagram,
    profile,
    register_sparse_backend,
    save_diagram,
    solve_sparse,
)

__all__ = [
    "Problem",
    "ContinuationProblem",
    "ContinuationProblemProtocol",
    "ParameterSet",
    "ParameterLens",
    "Equation",
    "EquationGroup",
    "Solution",
    "Branch",
    "BifurcationDiagram",
    "MyNewtonSolver",
    "NewtonSolver",
    "EigenSolver",
    "BorderedLinearSolver",
    "DirectBorderedLinearSolver",
    "KellerBorderedLinearSolver",
    "KrylovLinearSolver",
    "KrylovBorderedLinearSolver",
    "available_sparse_backends",
    "register_sparse_backend",
    "solve_sparse",
    "ObservableRecorder",
    "ContinuationEvent",
    "EventEmitter",
    "CheckpointPolicy",
    "save_diagram",
    "load_diagram",
    "profile",
    "Profiler",
    "time_steppers",
]
