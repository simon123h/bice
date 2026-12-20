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
    KrylovBorderedLinearSolver,
    KrylovLinearSolver,
    MyNewtonSolver,
    NewtonSolver,
    available_sparse_backends,
    register_sparse_backend,
    solve_sparse,
)
from .storage import (
    CheckpointPolicy,
    ContinuationEvent,
    EventEmitter,
    ObservableRecorder,
    load_diagram,
    save_diagram,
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
