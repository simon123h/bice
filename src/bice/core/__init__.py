"""The 'core' package contains all of bice's basic functionality."""

from .continuation_problem import (
    AttributeParameterLens,
    ContinuationProblem,
    ContinuationProblemProtocol,
    MappingParameterLens,
    ParameterLens,
    ParameterSet,
    ScalarParameterLens,
    StateHistory,
)
from .derivatives import (
    JAXDerivativeBackend,
    color_sparsity_pattern,
    dense_fd_jacobian,
    directional_d2f,
    directional_d3f,
    directional_jvp,
    sparse_fd_jacobian,
)
from .equation import Equation, EquationGroup
from .problem import Problem
from .profiling import Profiler, profile
from .solution import BifurcationDiagram, Branch, Solution
from .solvers import (
    BorderedLinearSolver,
    DirectBorderedLinearSolver,
    EigenSolver,
    KellerBorderedLinearSolver,
    MyNewtonSolver,
    NewtonSolver,
)

__all__ = [
    "Problem",
    "ContinuationProblem",
    "ContinuationProblemProtocol",
    "ParameterSet",
    "ParameterLens",
    "ScalarParameterLens",
    "MappingParameterLens",
    "AttributeParameterLens",
    "StateHistory",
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
    "JAXDerivativeBackend",
    "color_sparsity_pattern",
    "dense_fd_jacobian",
    "sparse_fd_jacobian",
    "directional_jvp",
    "directional_d2f",
    "directional_d3f",
    "profile",
    "Profiler",
]
