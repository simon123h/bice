"""Unit tests for sparse graph-colored FD Jacobians, directional derivatives, and JAX AD backend."""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import scipy.sparse as sp

from bice.core.derivatives import (
    JAXDerivativeBackend,
    color_sparsity_pattern,
    dense_fd_jacobian,
    directional_d2f,
    directional_d3f,
    directional_jvp,
    sparse_fd_jacobian,
)
from bice.core.types import Array
from bice.pde.finite_differences import AffineOperator, FiniteDifferencesEquation, PeriodicBC


def _assert_valid_coloring(sparsity: sp.spmatrix, colors: np.ndarray) -> None:
    """Verify no two columns sharing a nonzero row have the same color."""
    S = sp.csr_matrix(sparsity)
    for row in range(S.shape[0]):
        cols = S.indices[S.indptr[row] : S.indptr[row + 1]]
        row_colors = colors[cols]
        assert len(row_colors) == len(set(row_colors.tolist()))


def test_color_sparsity_pattern_1d_and_2d() -> None:
    """Verify Curtis-Powell-Reid coloring produces near-optimal color counts on 1D and 2D stencils."""
    # 1D tridiagonal (N=60) -> 3 colors
    N = 60
    tri = sp.diags([1.0, -2.0, 1.0], [-1, 0, 1], shape=(N, N), format="csr")
    c_tri = color_sparsity_pattern(tri)
    _assert_valid_coloring(tri, c_tri)
    assert int(c_tri.max()) + 1 == 3

    # 1D biharmonic (5-point stencil, N=60) -> 5 colors
    bih = tri @ tri
    c_bih = color_sparsity_pattern(bih)
    _assert_valid_coloring(bih, c_bih)
    assert int(c_bih.max()) + 1 <= 6

    # 2D 5-point Laplacian (12x12 = 144 DOFs) -> <= 7 colors (optimal is 5)
    nx = 12
    L1 = sp.diags([1.0, -2.0, 1.0], [-1, 0, 1], shape=(nx, nx), format="csr")
    I1 = sp.eye(nx, format="csr")
    L2 = sp.kron(I1, L1, format="csr") + sp.kron(L1, I1, format="csr")
    c_2d = color_sparsity_pattern(L2)
    _assert_valid_coloring(L2, c_2d)
    assert int(c_2d.max()) + 1 <= 7


def test_sparse_fd_jacobian_accuracy_and_call_count() -> None:
    """Verify sparse_fd_jacobian matches analytical Jacobian in O(num_colors) RHS calls."""
    N = 50
    L = sp.diags([1.0, -2.0, 1.0], [-1, 0, 1], shape=(N, N), format="csr")
    calls = 0

    def rhs(u: Array) -> Array:
        nonlocal calls
        calls += 1
        return np.asarray(L.dot(u) + 0.5 * u**2 - u**3)

    u = np.linspace(0.1, 1.2, N)
    J_exact = L + sp.diags(u - 3.0 * u**2, format="csr")

    colors = color_sparsity_pattern(L)
    num_colors = int(colors.max()) + 1
    assert num_colors == 3

    # Forward sparse FD: 1 base eval + 3 color evals = 4 calls (vs 51 dense!)
    calls = 0
    J_fwd = sparse_fd_jacobian(rhs, u, L, colors=colors, method="forward")
    assert calls == num_colors + 1
    assert sp.issparse(J_fwd)
    np.testing.assert_allclose(J_fwd.toarray(), J_exact.toarray(), rtol=1e-6, atol=1e-6)

    # Central sparse FD: 2 * 3 = 6 calls
    calls = 0
    J_cen = sparse_fd_jacobian(rhs, u, L, colors=colors, method="central")
    assert calls == 2 * num_colors
    np.testing.assert_allclose(J_cen.toarray(), J_exact.toarray(), rtol=1e-9, atol=1e-9)


def test_dense_fd_jacobian_large_scale_values() -> None:
    """Verify scaled FD step sizes remain accurate even when |u| >> 1."""

    def f(u: Array) -> Array:
        return np.array([u[0] ** 2 + 3.0 * u[0] * u[1], np.sin(u[1]) - u[0]])

    u = np.array([1e4, 2.5])
    J_exact = np.array([[2.0 * u[0] + 3.0 * u[1], 3.0 * u[0]], [-1.0, np.cos(u[1])]])

    J_fwd = dense_fd_jacobian(f, u, method="forward")
    J_cen = dense_fd_jacobian(f, u, method="central")
    np.testing.assert_allclose(J_fwd, J_exact, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(J_cen, J_exact, rtol=1e-7, atol=1e-7)


def test_directional_higher_order_derivatives() -> None:
    """Verify directional JVP, D^2F, and D^3F on a cubic polynomial system."""

    def f(u: Array) -> Array:
        x, y = u
        return np.array([x**3 + 2.0 * x * y**2, y**3 - x**2 * y])

    u = np.array([1.2, -0.7])
    v1 = np.array([0.4, 0.9])
    v2 = np.array([-0.5, 0.3])
    v3 = np.array([0.8, -0.6])

    # Analytical J(u) v1
    x, y = u
    J_exact = np.array([[3 * x**2 + 2 * y**2, 4 * x * y], [-2 * x * y, 3 * y**2 - x**2]])
    np.testing.assert_allclose(directional_jvp(f, u, v1), J_exact @ v1, rtol=1e-7)

    # Analytical D^2 f[v1, v2]
    # f0 = x^3 + 2 x y^2 => H0 = [[6x, 4y], [4y, 4x]]
    # f1 = y^3 - x^2 y   => H1 = [[-2y, -2x], [-2x, 6y]]
    H0 = np.array([[6 * x, 4 * y], [4 * y, 4 * x]])
    H1 = np.array([[-2 * y, -2 * x], [-2 * x, 6 * y]])
    d2_exact = np.array([v1 @ H0 @ v2, v1 @ H1 @ v2])
    np.testing.assert_allclose(directional_d2f(f, u, v1, v2), d2_exact, rtol=1e-5)

    # Analytical D^3 f[v1, v2, v3] (constant tensor for cubic polynomials!)
    # f0: d^3/dx^3 = 6, d^3/(dx dy^2) = 4
    # f1: d^3/dy^3 = 6, d^3/(dx^2 dy) = -2
    d3_0 = 6.0 * v1[0] * v2[0] * v3[0] + 4.0 * (v1[0] * v2[1] * v3[1] + v2[0] * v1[1] * v3[1] + v3[0] * v1[1] * v2[1])
    d3_1 = 6.0 * v1[1] * v2[1] * v3[1] - 2.0 * (v1[1] * v2[0] * v3[0] + v2[1] * v1[0] * v3[0] + v3[1] * v1[0] * v2[0])
    d3_exact = np.array([d3_0, d3_1])
    np.testing.assert_allclose(directional_d3f(f, u, v1, v2, v3), d3_exact, rtol=1e-4)


def test_fd_equation_stencil_sparsity_integration() -> None:
    """Verify FiniteDifferencesEquation.set_stencil_sparsity enables O(bandwidth) colored FD."""

    class BiharmonicEq(FiniteDifferencesEquation):
        def __init__(self, N: int) -> None:
            super().__init__(shape=(N,))
            self.x = [np.linspace(0.0, 20.0, N, endpoint=False)]
            self.bc = PeriodicBC()
            self.build_FD_matrices(approx_order=2)
            assert self.laplace is not None
            L = self.laplace.Q if isinstance(self.laplace, AffineOperator) else self.laplace
            self.lin_op = -L - L.dot(L)
            self.u = np.sin(2.0 * np.pi * self.x[0] / 20.0)
            self.rhs_calls = 0

        def rhs(self, u: Array) -> Array:
            self.rhs_calls += 1
            return np.asarray(self.lin_op.dot(u) - u**3)

    N = 40
    eq = BiharmonicEq(N)
    # Dense FD baseline
    eq.rhs_calls = 0
    J_dense = eq.jacobian(eq.u)
    assert eq.rhs_calls == N + 1

    # Enable 4th-order stencil sparsity -> O(bandwidth) colors instead of N = 40
    eq.set_stencil_sparsity(max_derivative_order=4)
    eq.rhs_calls = 0
    J_sparse = eq.jacobian(eq.u)
    assert sp.issparse(J_sparse)
    assert eq.rhs_calls <= 16  # dramatic speedup over N + 1 = 41
    np.testing.assert_allclose(J_sparse.toarray(), J_dense.toarray(), rtol=1e-6, atol=1e-6)


def test_jax_backend_missing_dependency_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify JAXDerivativeBackend raises an actionable ImportError when JAX is not installed."""
    import importlib

    real_import = importlib.import_module

    def fake_import(name: str, package: str | None = None) -> Any:
        if name in ("jax", "jax.numpy"):
            raise ImportError("No module named 'jax'")
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", fake_import)
    with pytest.raises(ImportError, match=r"bice\[jax\]"):
        JAXDerivativeBackend(lambda u, p: u + p)


def _make_fake_jax() -> tuple[Any, Any]:
    """Minimal NumPy-backed JAX shim implementing jit, jvp, vjp, jacfwd, and vmap for unit testing."""

    def jit(fn: Callable[..., Any]) -> Callable[..., Any]:
        return fn

    def jvp(fn: Callable[[Any], Any], primals: tuple[Any, ...], tangents: tuple[Any, ...]) -> tuple[Any, Any]:
        (x,) = primals
        (v,) = tangents
        x_arr = np.asarray(x, dtype=np.float64)
        v_arr = np.asarray(v, dtype=np.float64)
        primal_out = fn(x_arr)
        tangent_out = directional_jvp(fn, x_arr, v_arr, eps=1e-3)
        return primal_out, tangent_out

    def jacfwd(fn: Callable[..., Any], argnums: int = 0) -> Callable[..., Any]:
        def wrapped(*args: Any) -> Any:
            target = args[argnums]
            if isinstance(target, dict):
                out: dict[str, Any] = {}
                for key, val in target.items():
                    h = 1e-6 * max(1.0, abs(float(val)))
                    d_plus = dict(target)
                    d_minus = dict(target)
                    d_plus[key] = float(val) + h
                    d_minus[key] = float(val) - h
                    args_p = list(args)
                    args_m = list(args)
                    args_p[argnums] = d_plus
                    args_m[argnums] = d_minus
                    out[key] = (np.asarray(fn(*args_p)) - np.asarray(fn(*args_m))) / (2.0 * h)
                return out
            if np.ndim(target) == 0:
                val = float(target)
                h = 1e-6 * max(1.0, abs(val))
                args_p = list(args)
                args_m = list(args)
                args_p[argnums] = val + h
                args_m[argnums] = val - h
                return (np.asarray(fn(*args_p)) - np.asarray(fn(*args_m))) / (2.0 * h)
            x_arr = np.asarray(target, dtype=np.float64)

            def sub(x: Array) -> Array:
                new_args = list(args)
                new_args[argnums] = x
                return np.asarray(fn(*new_args))

            return dense_fd_jacobian(sub, x_arr, method="central")

        return wrapped

    def vjp(fn: Callable[[Any], Any], x: Any) -> tuple[Any, Callable[[Any], tuple[Any]]]:
        x_arr = np.asarray(x, dtype=np.float64)
        J = dense_fd_jacobian(fn, x_arr, method="central")
        return fn(x_arr), lambda w: (J.T @ np.asarray(w),)

    def vmap(fn: Callable[..., Any], in_axes: tuple[Any, ...] = (0,)) -> Callable[..., Any]:
        def mapped(*args: Any) -> Any:
            batch_idx = next(i for i, ax in enumerate(in_axes) if ax is not None)
            batch = args[batch_idx]
            results = []
            for item in batch:
                call_args = [item if i == batch_idx else arg for i, arg in enumerate(args)]
                results.append(fn(*call_args))
            return np.stack(results, axis=0)

        return mapped

    fake_jax = SimpleNamespace(jit=jit, jvp=jvp, vjp=vjp, jacfwd=jacfwd, vmap=vmap)
    return fake_jax, np


def test_jax_derivative_backend_full_interface() -> None:
    """Verify JAXDerivativeBackend dense/sparse Jacobian, df_dp, JVP, VJP, D2F, D3F, and LinearOperator."""
    fake_jax, fake_jnp = _make_fake_jax()

    N = 10
    L = sp.diags([1.0, -2.0, 1.0], [-1, 0, 1], shape=(N, N), format="csr")
    L_dense = L.toarray()

    def f(u: Array, p: float) -> Array:
        return L_dense @ u + p * u - u**3

    u = np.linspace(0.2, 1.0, N)
    p = 0.75
    J_exact = L_dense + np.diag(p - 3.0 * u**2)

    # 1. Dense mode
    backend_dense = JAXDerivativeBackend(f, jit=False, jax_module=fake_jax, jnp_module=fake_jnp)
    np.testing.assert_allclose(backend_dense.rhs(u, p), f(u, p))
    np.testing.assert_allclose(backend_dense.jacobian(u, p), J_exact, rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(backend_dense.df_dp(u, p), u, rtol=1e-7)

    # 2. Sparse colored mode
    backend_sparse = JAXDerivativeBackend(f, sparsity=L, jit=True, jax_module=fake_jax, jnp_module=fake_jnp)
    J_sp = backend_sparse.jacobian(u, p)
    assert sp.issparse(J_sp)
    np.testing.assert_allclose(J_sp.toarray(), J_exact, rtol=1e-4, atol=1e-4)

    # 3. Matrix-free JVP, VJP, LinearOperator
    v = np.sin(np.arange(N, dtype=np.float64))
    w = np.cos(np.arange(N, dtype=np.float64))
    op = backend_sparse.linear_operator(u, p)
    np.testing.assert_allclose(op.matvec(v), J_exact @ v, rtol=1e-4)
    np.testing.assert_allclose(op.rmatvec(w), J_exact.T @ w, rtol=1e-6)

    # 4. Higher-order directional derivatives: for -u^3, D^2f[v1,v2] = -6*u*v1*v2, D^3f[v1,v2,v3] = -6*v1*v2*v3
    v1 = np.ones(N) * 0.5
    v2 = np.linspace(0.2, 0.8, N)
    v3 = np.linspace(-0.4, 0.6, N)
    np.testing.assert_allclose(backend_dense.d2f(u, p, v1, v2), -6.0 * u * v1 * v2, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(backend_dense.d3f(u, p, v1, v2, v3), -6.0 * v1 * v2 * v3, rtol=1e-4, atol=1e-4)
