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
from .constraints import ConstraintEquation, TranslationConstraint, VolumeConstraint
from .continuation_steppers import NaturalContinuation, PseudoArclengthContinuation
from .deflation import DeflationOperator
from .timeperiodic import TimePeriodicOrbitHandler

__all__ = [
    "NaturalContinuation",
    "PseudoArclengthContinuation",
    "ConstraintEquation",
    "VolumeConstraint",
    "TranslationConstraint",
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
    "DeflationOperator",
    "TimePeriodicOrbitHandler",
]
