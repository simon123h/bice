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
    Branch,
    ContinuationProblem,
    ContinuationProblemProtocol,
    EigenSolver,
    Equation,
    EquationGroup,
    MyNewtonSolver,
    NewtonSolver,
    ParameterLens,
    ParameterSet,
    Problem,
    Profiler,
    Solution,
    profile,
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
    "profile",
    "Profiler",
    "time_steppers",
]
