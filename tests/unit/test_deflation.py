"""Unit tests for the DeflationOperator."""

import numpy as np
import pytest
import scipy.sparse as sp

from bice.continuation.deflation import DeflationOperator
from bice.core.solvers import MyNewtonSolver
from bice.core.types import Array, Matrix


def system_2d(u: Array) -> Array:
    """F(x, y) = [x^2 - 1, y^2 - 4] with 4 distinct roots (+-1, +-2)."""
    x, y = u
    return np.array([x**2 - 1.0, y**2 - 4.0])


def system_2d_jac(u: Array) -> Matrix:
    """Sparse Jacobian of system_2d."""
    x, y = u
    return sp.diags([2.0 * x, 2.0 * y], format="csr")


def test_deflation_gradient_matches_finite_differences() -> None:
    """Verify D_operator matches central finite differences even with shift != 0."""
    defl = DeflationOperator()
    defl.p = 1.5
    defl.shift = 0.75
    defl.add_solution(np.array([1.0, 2.0]))
    defl.add_solution(np.array([-1.0, 2.0]))

    u = np.array([0.3, -0.8])
    grad = defl.D_operator(u)

    eps = 1e-6
    grad_fd = np.zeros_like(u)
    for i in range(u.size):
        du = np.zeros_like(u)
        du[i] = eps
        grad_fd[i] = (defl.operator(u + du) - defl.operator(u - du)) / (2.0 * eps)

    np.testing.assert_allclose(grad, grad_fd, rtol=1e-7, atol=1e-9)


def test_deflated_jacobian_matches_finite_differences() -> None:
    """Verify deflated_jacobian uses the exact rank-1 outer product."""
    defl = DeflationOperator()
    defl.p = 2.0
    defl.shift = 0.5
    defl.add_solution(np.array([1.0, 2.0]))

    f_defl = defl.deflated_rhs(system_2d)
    j_defl = defl.deflated_jacobian(system_2d, system_2d_jac)

    u = np.array([0.4, 1.1])
    J = np.asarray(j_defl(u))

    eps = 1e-6
    J_fd = np.zeros((2, 2))
    for i in range(2):
        du = np.zeros(2)
        du[i] = eps
        J_fd[:, i] = (f_defl(u + du) - f_defl(u - du)) / (2.0 * eps)

    # Off-diagonal entries must be non-zero because of the rank-1 outer product F(u) (dM/du)^T
    assert abs(J[0, 1]) > 1e-3
    assert abs(J[1, 0]) > 1e-3
    np.testing.assert_allclose(J, J_fd, rtol=1e-7, atol=1e-9)


def test_sherman_morrison_step_matches_dense_deflated_step() -> None:
    """Verify Sherman-Morrison step equals dense solve of deflated Jacobian."""
    defl = DeflationOperator()
    defl.add_solution(np.array([1.0, 2.0]))
    defl.add_solution(np.array([1.0, -2.0]))

    u = np.array([0.5, 0.7])
    du_sm = defl.newton_step(u, system_2d, system_2d_jac)

    f_defl = defl.deflated_rhs(system_2d)(u)
    J_defl = np.asarray(defl.deflated_jacobian(system_2d, system_2d_jac)(u))
    du_dense = np.linalg.solve(J_defl, f_defl)

    np.testing.assert_allclose(du_sm, du_dense, rtol=1e-12, atol=1e-12)


def test_deflated_solve_finds_distinct_solutions() -> None:
    """Verify deflated Newton discovers another root from the same initial guess."""
    defl = DeflationOperator()
    defl.p = 1.0
    defl.shift = 1.0
    u0 = np.array([0.8, 1.5])

    # First root without deflation: (1, 2)
    root1 = defl.solve(system_2d, u0, system_2d_jac)
    np.testing.assert_allclose(root1, [1.0, 2.0], atol=1e-7)

    # Deflate root1 and solve from a nearby guess using sparse Sherman-Morrison Newton
    defl.add_solution(root1)
    root2 = defl.solve(system_2d, np.array([0.6, 1.2]), system_2d_jac)
    np.testing.assert_allclose(system_2d(root2), [0.0, 0.0], atol=1e-7)
    assert np.linalg.norm(root2 - root1) > 1.0

    # Also verify MyNewtonSolver works with deflated_rhs + deflated_jacobian
    solver = MyNewtonSolver()
    root2_dense = solver.solve(
        defl.deflated_rhs(system_2d),
        np.array([0.6, 1.2]),
        defl.deflated_jacobian(system_2d, system_2d_jac),
    )
    np.testing.assert_allclose(root2_dense, root2, atol=1e-6)


def test_remove_solution_with_numpy_arrays() -> None:
    """Verify remove_solution handles multi-element NumPy arrays cleanly."""
    defl = DeflationOperator()
    s1 = np.array([1.0, 2.0])
    s2 = np.array([-1.0, 2.0])
    defl.add_solution(s1)
    defl.add_solution(s2)

    defl.remove_solution(np.array([1.0, 2.0]))
    assert len(defl.solutions) == 1
    np.testing.assert_array_equal(defl.solutions[0], s2)

    with pytest.raises(ValueError):
        defl.remove_solution(np.array([0.0, 0.0]))
