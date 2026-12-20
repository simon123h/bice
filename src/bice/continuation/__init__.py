"""
Continuation and bifurcation tracking functionality.

This package provides classes for path continuation (natural, pseudo-arclength)
and bifurcation analysis (branch switching, tracking).
"""

from .bifurcations import BifurcationConstraint
from .codim1 import (
    BifurcationPoint,
    compute_null_vectors,
    fold_test_function,
    hopf_test_function,
    locate_branch_point,
    locate_fold,
    locate_hopf,
    solve_2bordered,
    solve_complex_bordered,
)
from .codim2 import (
    Codim2Branch,
    Codim2Point,
    continue_branch_point_curve,
    continue_fold_curve,
    continue_hopf_curve,
)
from .collocation import (
    OrthogonalCollocationProblem,
    PeriodicOrbitSolution,
    gauss_legendre_collocation_matrices,
    periodic_qr_floquet_multipliers,
)
from .constraints import (
    ConstraintEquation,
    FreezingConstraint,
    TranslationConstraint,
    VolumeConstraint,
    so2_rotation_generator,
)
from .continuation_steppers import NaturalContinuation, PseudoArclengthContinuation
from .cycle_bifurcations import (
    CycleBifurcationPoint,
    CycleBranch,
    CycleCodim2Branch,
    CycleCodim2Point,
    CyclePoint,
    classify_cycle_bifurcation,
    continue_cycle_bifurcation_curve,
    continue_periodic_orbit,
    locate_cycle_bifurcation,
    switch_cycle_branch_point,
    switch_period_doubling,
)
from .deflation import DeflationOperator
from .normal_forms import (
    BranchSwitchGuess,
    HopfBranchGuess,
    HopfNormalForm,
    NonSimpleNormalForm,
    SteadyNormalForm,
    compute_hopf_normal_form,
    compute_non_simple_normal_form,
    compute_steady_normal_form,
    switch_hopf_branch,
    switch_non_simple_branches,
    switch_steady_branch,
)
from .shooting import (
    HarmonicBalanceProblem,
    MultipleShootingProblem,
    ScipyIntegrator,
    TimeIntegratorProtocol,
    fourier_diff_matrix,
)
from .timeperiodic import TimePeriodicOrbitHandler

__all__ = [
    "NaturalContinuation",
    "PseudoArclengthContinuation",
    "ConstraintEquation",
    "VolumeConstraint",
    "TranslationConstraint",
    "FreezingConstraint",
    "so2_rotation_generator",
    "BifurcationConstraint",
    "BifurcationPoint",
    "compute_null_vectors",
    "fold_test_function",
    "hopf_test_function",
    "locate_fold",
    "locate_branch_point",
    "locate_hopf",
    "solve_2bordered",
    "solve_complex_bordered",
    "Codim2Point",
    "Codim2Branch",
    "continue_fold_curve",
    "continue_hopf_curve",
    "continue_branch_point_curve",
    "OrthogonalCollocationProblem",
    "PeriodicOrbitSolution",
    "gauss_legendre_collocation_matrices",
    "periodic_qr_floquet_multipliers",
    "CyclePoint",
    "CycleBranch",
    "CycleBifurcationPoint",
    "CycleCodim2Point",
    "CycleCodim2Branch",
    "classify_cycle_bifurcation",
    "continue_periodic_orbit",
    "switch_period_doubling",
    "switch_cycle_branch_point",
    "locate_cycle_bifurcation",
    "continue_cycle_bifurcation_curve",
    "SteadyNormalForm",
    "NonSimpleNormalForm",
    "HopfNormalForm",
    "BranchSwitchGuess",
    "HopfBranchGuess",
    "compute_steady_normal_form",
    "compute_non_simple_normal_form",
    "compute_hopf_normal_form",
    "switch_steady_branch",
    "switch_non_simple_branches",
    "switch_hopf_branch",
    "TimeIntegratorProtocol",
    "ScipyIntegrator",
    "MultipleShootingProblem",
    "HarmonicBalanceProblem",
    "fourier_diff_matrix",
    "DeflationOperator",
    "TimePeriodicOrbitHandler",
]
