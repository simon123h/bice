"""Unit tests for steady, equivariant (non-simple), and Hopf normal forms and automatic branch switching."""

from __future__ import annotations

import numpy as np
import pytest

from bice import ContinuationProblem, Equation, ParameterSet, Problem
from bice.continuation.codim1 import locate_branch_point, locate_fold, locate_hopf
from bice.continuation.normal_forms import (
    compute_hopf_normal_form,
    compute_non_simple_normal_form,
    compute_steady_normal_form,
    switch_hopf_branch,
    switch_non_simple_branches,
    switch_steady_branch,
)
from bice.core.solvers import MyNewtonSolver
from bice.core.types import Array, Matrix


def test_steady_normal_form_classification_and_branch_switching() -> None:
    """Verify fold, cusp, transcritical, super/subcritical pitchfork, and center-manifold coupling."""
    # 1. Fold: p - u^2 = 0
    p_fold = ContinuationProblem(
        F=lambda u, p: p - u**2,
        u0=np.array([0.2]),
        params=0.05,
        J=lambda u, p: np.array([[-2.0 * u[0]]]),
        dFdp=lambda u, p: np.ones_like(u),
    )
    lp = locate_fold(p_fold)
    nf_fold = compute_steady_normal_form(p_fold, lp)
    assert nf_fold.kind == "fold"
    assert abs(nf_fold.a0) == pytest.approx(1.0, abs=1e-4)
    assert abs(nf_fold.a1) == pytest.approx(2.0, abs=1e-3)

    # 2. Cusp: p - u^3 = 0 at (0, 0)
    p_cusp = ContinuationProblem(
        F=lambda u, p: p - u**3,
        u0=np.array([0.0]),
        params=0.0,
        J=lambda u, p: np.array([[-3.0 * u[0] ** 2]]),
        dFdp=lambda u, p: np.ones_like(u),
    )
    lp_cusp = locate_fold(p_cusp, u0=np.array([0.0]), p0=0.0, v0=np.array([1.0]), w0=np.array([1.0]))
    nf_cusp = compute_steady_normal_form(p_cusp, lp_cusp)
    assert nf_cusp.kind == "cusp"
    assert abs(nf_cusp.a1) < 1e-5
    assert abs(nf_cusp.a2) == pytest.approx(6.0, abs=1e-2)

    # 3. Transcritical: r * u - u^2 = 0 -> switch_steady_branch lands on u = r
    p_tc = ContinuationProblem(
        F=lambda u, r: r * u - u**2,
        u0=np.array([0.15]),
        params=0.1,
        J=lambda u, r: np.array([[r - 2.0 * u[0]]]),
        dFdp=lambda u, r: u,
    )
    bp_tc = locate_branch_point(p_tc)
    nf_tc = compute_steady_normal_form(p_tc, bp_tc)
    assert nf_tc.kind == "transcritical"
    g_tc = switch_steady_branch(p_tc, nf_tc, amplitude=0.1, sign=1.0, correct=True)
    assert g_tc.p == pytest.approx(0.1, abs=1e-4)
    np.testing.assert_allclose(g_tc.u, [g_tc.p], atol=1e-7)

    # 4. Supercritical pitchfork: r * u - u^3 = 0 -> bifurcates to r > 0
    p_sup = ContinuationProblem(
        F=lambda u, r: r * u - u**3,
        u0=np.array([0.2]),
        params=0.15,
        J=lambda u, r: np.array([[r - 3.0 * u[0] ** 2]]),
        dFdp=lambda u, r: u,
    )
    bp_sup = locate_branch_point(p_sup)
    nf_sup = compute_steady_normal_form(p_sup, bp_sup)
    assert nf_sup.kind == "supercritical_pitchfork"
    g_sup = switch_steady_branch(p_sup, nf_sup, amplitude=0.2, sign=1.0, correct=True)
    assert g_sup.p > 0.0
    assert abs(g_sup.u[0]) == pytest.approx(np.sqrt(g_sup.p), rel=1e-6)

    # 5. Subcritical pitchfork: r * u + u^3 = 0 -> bifurcates to r < 0
    p_sub = ContinuationProblem(
        F=lambda u, r: r * u + u**3,
        u0=np.array([0.2]),
        params=-0.15,
        J=lambda u, r: np.array([[r + 3.0 * u[0] ** 2]]),
        dFdp=lambda u, r: u,
    )
    bp_sub = locate_branch_point(p_sub)
    nf_sub = compute_steady_normal_form(p_sub, bp_sub)
    assert nf_sub.kind == "subcritical_pitchfork"
    g_sub = switch_steady_branch(p_sub, nf_sub, amplitude=0.2, sign=-1.0, correct=True)
    assert g_sub.p < 0.0
    assert abs(g_sub.u[0]) == pytest.approx(np.sqrt(-g_sub.p), rel=1e-6)

    # 6. 2D coupled pitchfork with non-zero center-manifold quadratic correction h2 = (0, 2):
    # F1 = r*u1 - 2*u1^3 + u1*u2, F2 = -u2 + u1^2 => on center manifold u2 = u1^2 => F1 = r*u1 - u1^3
    p_cm = ContinuationProblem(
        F=lambda u, r: np.array([r * u[0] - 2.0 * u[0] ** 3 + u[0] * u[1], -u[1] + u[0] ** 2]),
        u0=np.array([0.1, 0.01]),
        params=0.1,
        J=lambda u, r: np.array([[r - 6.0 * u[0] ** 2 + u[1], u[0]], [2.0 * u[0], -1.0]]),
        dFdp=lambda u, r: np.array([u[0], 0.0]),
    )
    bp_cm = locate_branch_point(p_cm)
    nf_cm = compute_steady_normal_form(p_cm, bp_cm)
    assert nf_cm.kind == "supercritical_pitchfork"
    # Effective cubic coefficient is -6 (NOT -12, proving center manifold h2 correction is included!)
    assert nf_cm.a2 == pytest.approx(-6.0, abs=1e-2)
    np.testing.assert_allclose(nf_cm.h2, [0.0, 2.0], atol=1e-3)
    g_cm = switch_steady_branch(p_cm, nf_cm, amplitude=0.2, sign=1.0, correct=True)
    assert abs(g_cm.u[0]) == pytest.approx(np.sqrt(g_cm.p), rel=1e-5)
    assert g_cm.u[1] == pytest.approx(g_cm.u[0] ** 2, rel=1e-5)


def test_non_simple_equivariant_d4_and_hexagon_branch_switching() -> None:
    """Verify NonSimpleNormalForm discovers all rolls+squares (D4 cubic ABE) and hexagons (quadratic ABE)."""
    # 1. D4-symmetric cubic pattern-formation system (2D kernel at r = 0):
    #    F1 = r*a1 - a1^3 - 2*a1*a2^2, F2 = r*a2 - a2^3 - 2*a1^2*a2
    #    Rolls: (+-sqrt(r), 0), (0, +-sqrt(r))  [4 branches]
    #    Squares: (+-sqrt(r/3), +-sqrt(r/3))    [4 branches]
    d4 = ContinuationProblem(
        F=lambda u, r: np.array([r * u[0] - u[0] ** 3 - 2.0 * u[0] * u[1] ** 2, r * u[1] - u[1] ** 3 - 2.0 * u[0] ** 2 * u[1]]),
        u0=np.array([0.0, 0.0]),
        params=0.0,
    )
    nf_d4 = compute_non_simple_normal_form(d4, u0=np.array([0.0, 0.0]), p0=0.0, kernel_dim=2)
    assert nf_d4.degree == 3
    guesses_d4 = switch_non_simple_branches(d4, nf_d4, delta_p_mag=0.09, correct=True)
    assert len(guesses_d4) == 8

    n_rolls = 0
    n_squares = 0
    for g in guesses_d4:
        assert g.p == pytest.approx(0.09)
        assert float(np.max(np.abs(d4.eval_rhs(g.u, g.p)))) < 1e-7
        a1, a2 = abs(g.u[0]), abs(g.u[1])
        if min(a1, a2) < 1e-4 and max(a1, a2) == pytest.approx(0.3, abs=1e-4):
            n_rolls += 1
        elif a1 == pytest.approx(np.sqrt(0.03), abs=1e-4) and a2 == pytest.approx(np.sqrt(0.03), abs=1e-4):
            n_squares += 1
    assert n_rolls == 4
    assert n_squares == 4

    # 2. 3-mode hexagonal quadratic resonance (3D kernel at r = 0):
    #    F_i = r*a_i + a_j*a_k - a_i^3 (cyclic)
    #    Hexagons: a_1 = a_2 = a_3 = -r (for small r), plus sign-flipped hexagons (-a, -a, +a)
    hex_prob = ContinuationProblem(
        F=lambda u, r: np.array(
            [
                r * u[0] + u[1] * u[2] - u[0] ** 3,
                r * u[1] + u[2] * u[0] - u[1] ** 3,
                r * u[2] + u[0] * u[1] - u[2] ** 3,
            ]
        ),
        u0=np.zeros(3),
        params=0.0,
    )
    hex_prob.newton_solver.convergence_tolerance = 1e-10
    nf_hex = compute_non_simple_normal_form(hex_prob, u0=np.zeros(3), p0=0.0, kernel_dim=3)
    assert nf_hex.degree == 2
    guesses_hex = switch_non_simple_branches(hex_prob, nf_hex, delta_p_mag=0.02, correct=True)
    # Should discover the hexagonal solutions (all |a_i| ≈ |r| = 0.02)
    assert len(guesses_hex) >= 4
    for g in guesses_hex:
        assert float(np.max(np.abs(hex_prob.eval_rhs(g.u, g.p)))) < 1e-7


def test_hopf_normal_form_lyapunov_coefficient_and_automatic_po_branch_switch() -> None:
    """Verify exact l1 for Stuart-Landau (super/sub/bautin) and automatic Hopf->PO branch switching on Brusselator."""
    omega = 2.0

    # 1. Stuart-Landau family: dot(z) = (mu + i*omega) z + beta * z |z|^2 - z |z|^4
    #    Exact Kuznetsov first Lyapunov coefficient: l1 = 2 * beta / omega
    for beta, expected_kind in [(-1.0, "supercritical"), (1.0, "subcritical"), (0.0, "bautin")]:

        def sl_f(u: Array, mu: float, b: float = beta) -> Array:
            x, y = u
            r2 = x * x + y * y
            return np.array(
                [
                    mu * x - omega * y + b * x * r2 - x * r2 * r2,
                    omega * x + mu * y + b * y * r2 - y * r2 * r2,
                ]
            )

        prob = ContinuationProblem(F=sl_f, u0=np.array([0.0, 0.0]), params=-0.1)
        hp = locate_hopf(prob, omega0=1.8, tol=1e-11)
        nf = compute_hopf_normal_form(prob, hp, bautin_tol=1e-3)
        assert nf.kind == expected_kind
        assert nf.l1 == pytest.approx(2.0 * beta / omega, abs=1e-2)

    # 2. Brusselator: non-zero quadratic terms (tests h11 & h20!) + direct Hopf->PO branch switching
    class BrusselatorEq(Equation):
        def __init__(self, a: float = 1.0, b: float = 1.9) -> None:
            super().__init__(shape=(2,))
            self.a = a
            self.b = b
            self.u = np.array([a, b / a])

        def rhs(self, u: Array) -> Array:
            x, y = u
            return np.array([self.a - (self.b + 1.0) * x + x * x * y, self.b * x - x * x * y])

        def jacobian(self, u: Array) -> Matrix:
            x, y = u
            return np.array([[-(self.b + 1.0) + 2.0 * x * y, x * x], [self.b - 2.0 * x * y, -x * x]])

    eq_prob = Problem()
    bruss = BrusselatorEq(a=1.0, b=1.9)
    eq_prob.add_equation(bruss)
    eq_prob.continuation_parameter = (bruss, "b")

    hp_bruss = locate_hopf(eq_prob, omega0=0.9, tol=1e-11)
    assert hp_bruss.converged
    assert hp_bruss.p == pytest.approx(2.0, abs=1e-10)
    assert hp_bruss.omega == pytest.approx(1.0, abs=1e-10)

    nf_bruss = compute_hopf_normal_form(eq_prob, hp_bruss)
    assert nf_bruss.kind == "supercritical"
    assert nf_bruss.l1 < -0.1  # Brusselator Hopf is strictly supercritical

    # Automatic Hopf branch switching: initializes TimePeriodicOrbitHandler with NO time-stepping!
    po_guess = switch_hopf_branch(
        eq_prob,
        hp_bruss,
        amplitude=0.25,
        Nt=50,
        normal_form=nf_bruss,
        reference_equation=bruss,
    )
    assert po_guess.handler is not None
    assert po_guess.p > hp_bruss.p  # supercritical -> bifurcates into b > 2.0

    # Refine directly onto the true Brusselator limit cycle with Newton, then continue!
    po_prob = Problem()
    po_prob.add_equation(po_guess.handler)
    po_prob.continuation_parameter = (bruss, "b")
    po_prob.set_continuation_parameter(po_guess.p)
    po_prob.newton_solver = MyNewtonSolver()
    po_prob.newton_solver.convergence_tolerance = 1e-8
    po_prob.settings.neigs = 0

    po_prob.newton_solve()
    assert float(np.max(np.abs(po_prob.rhs(po_prob.u)))) < 1e-8
    # Orbit must be genuinely non-constant (amplitude > 0.1) and stable (all |mu| <= 1 + tol)
    orbit = po_guess.handler.u_orbit()
    assert float(np.max(orbit[:, 0]) - np.min(orbit[:, 0])) > 0.1
    muls = np.abs(po_guess.handler.floquet_multipliers(use_cache=False))
    assert float(np.max(muls)) == pytest.approx(1.0, abs=2e-2)
    assert float(np.min(muls)) < 0.99

    # Continue the newly switched periodic orbit branch!
    po_prob.continuation_stepper.ds = 0.2
    po_prob.continuation_step()
    assert float(np.max(np.abs(po_prob.rhs(po_prob.u)))) < 1e-7
    assert po_prob.get_continuation_parameter() > hp_bruss.p


def test_hopf_normal_form_with_continuation_problem_and_params() -> None:
    """Verify compute_hopf_normal_form works cleanly with ContinuationProblem + ParameterSet."""
    prob = ContinuationProblem(
        F=lambda u, p: np.array(
            [
                p["mu"] * u[0] - p["w"] * u[1] - u[0] * (u[0] ** 2 + u[1] ** 2),
                p["w"] * u[0] + p["mu"] * u[1] - u[1] * (u[0] ** 2 + u[1] ** 2),
            ]
        ),
        u0=np.array([0.0, 0.0]),
        params=ParameterSet(mu=-0.2, w=3.0),
        param="mu",
    )
    hp = locate_hopf(prob, omega0=2.5)
    nf = compute_hopf_normal_form(prob, hp)
    assert nf.kind == "supercritical"
    assert nf.l1 == pytest.approx(-2.0 / 3.0, abs=1e-2)
