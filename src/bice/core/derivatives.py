"""Derivative computation backends: sparse graph-colored FD, directional derivatives, and optional JAX AD."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any, Literal, cast

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .types import Array, ArrayLike, Matrix, RealArray

# Optimal float64 finite-difference step constants
FD_EPS_FORWARD: float = float(np.sqrt(np.finfo(np.float64).eps))  # ~1.49e-8
FD_EPS_CENTRAL: float = float(np.finfo(np.float64).eps ** (1.0 / 3.0))  # ~6.05e-6


def color_sparsity_pattern(sparsity: Matrix) -> np.ndarray[Any, np.dtype[np.intp]]:
    """
    Compute a distance-2 column coloring of a sparse Jacobian pattern.

    Uses the Curtis-Powell-Reid greedy algorithm: two columns may share the
    same color (and thus be perturbed simultaneously in finite differences or
    forward-mode AD) if and only if they share no common nonzero row.

    Parameters
    ----------
    sparsity
        Matrix (sparse or dense) whose nonzero entries define the Jacobian
        sparsity pattern of shape ``(m, n)``.

    Returns
    -------
    np.ndarray
        Integer array of length ``n`` mapping each column to its color index
        in ``0 .. num_colors - 1``.
    """
    S = sp.csc_matrix(sparsity)
    S.eliminate_zeros()
    # Replace entries with 1 so S^T @ S encodes structural column conflicts
    S_bin = sp.csc_matrix((np.ones(S.nnz, dtype=np.int32), S.indices, S.indptr), shape=S.shape)
    adj = (S_bin.T @ S_bin).tocsr()

    n = S.shape[1]
    colors = np.full(n, -1, dtype=np.intp)
    used_mark = np.full(n, -1, dtype=np.intp)

    # Order columns by descending conflict degree (largest-first heuristic)
    degrees = np.diff(adj.indptr)
    order = np.argsort(-degrees, kind="stable")

    for col in order:
        start, end = adj.indptr[col], adj.indptr[col + 1]
        for nbr in adj.indices[start:end]:
            c = colors[nbr]
            if c >= 0:
                used_mark[c] = col
        # Assign smallest available color
        color = 0
        while used_mark[color] == col:
            color += 1
        colors[col] = color

    return colors


def dense_fd_jacobian(
    f: Callable[[Array], Array],
    u: Array,
    method: Literal["forward", "central"] = "forward",
    eps: float | None = None,
) -> Array:
    """
    Compute a dense finite-difference Jacobian with scaled perturbation sizes.

    Parameters
    ----------
    f
        Vector-valued function mapping a 1D array of length ``n`` to a 1D array
        of length ``m``.
    u
        Evaluation point (1D array of length ``n``).
    method
        ``"forward"`` (default, ``n + 1`` evaluations) or ``"central"``
        (``2n`` evaluations, higher accuracy).
    eps
        Base perturbation size. Defaults to ``sqrt(eps_mach)`` for forward
        differences and ``eps_mach**(1/3)`` for central differences.

    Returns
    -------
    Array
        Dense ``(m, n)`` Jacobian matrix.
    """
    u_vec = np.asarray(u).ravel()
    n = u_vec.size
    step_base = eps if eps is not None else (FD_EPS_CENTRAL if method == "central" else FD_EPS_FORWARD)

    if method == "central":
        u_work = u_vec.copy()
        cols: list[Array] = []
        for j in range(n):
            u_j = u_work[j]
            h = step_base * max(1.0, float(np.abs(u_j)))
            u_work[j] = u_j + h
            f_plus = np.asarray(f(u_work)).ravel()
            u_work[j] = u_j - h
            f_minus = np.asarray(f(u_work)).ravel()
            u_work[j] = u_j
            cols.append((f_plus - f_minus) / (2.0 * h))
        return np.column_stack(cols) if cols else np.zeros((0, 0), dtype=u_vec.dtype)

    f0 = np.asarray(f(u_vec)).ravel()
    m = f0.size
    J = np.zeros((m, n), dtype=np.result_type(u_vec.dtype, f0.dtype))
    u_work = u_vec.copy()
    for j in range(n):
        u_j = u_work[j]
        h = step_base * max(1.0, float(np.abs(u_j)))
        u_work[j] = u_j + h
        f1 = np.asarray(f(u_work)).ravel()
        J[:, j] = (f1 - f0) / h
        u_work[j] = u_j
    return J


def sparse_fd_jacobian(
    f: Callable[[Array], Array],
    u: Array,
    sparsity: Matrix,
    colors: np.ndarray[Any, np.dtype[np.intp]] | None = None,
    method: Literal["forward", "central"] = "forward",
    eps: float | None = None,
) -> sp.csr_matrix:
    """
    Compute a sparse finite-difference Jacobian using column graph coloring.

    Reduces RHS evaluations from ``O(N)`` to ``O(num_colors)`` (e.g., 3 for 1D
    tridiagonal PDEs, 5 for 1D biharmonic or 2D 5-point Laplacian PDEs) without
    ever allocating a dense ``N x N`` matrix.

    Parameters
    ----------
    f
        Vector-valued function mapping a 1D array of length ``n`` to length ``m``.
    u
        Evaluation point (1D array of length ``n``).
    sparsity
        Sparsity pattern matrix of shape ``(m, n)``.
    colors
        Optional precomputed column coloring from :func:`color_sparsity_pattern`.
    method
        ``"forward"`` or ``"central"``.
    eps
        Base perturbation size.

    Returns
    -------
    sp.csr_matrix
        Sparse ``(m, n)`` Jacobian matrix.
    """
    u_vec = np.asarray(u).ravel()
    S = sp.csc_matrix(sparsity)
    S.eliminate_zeros()
    m, n = S.shape
    if u_vec.size != n:
        raise ValueError(f"Sparsity pattern has {n} columns, but u has {u_vec.size} entries.")

    if colors is None:
        colors = color_sparsity_pattern(S)

    step_base = eps if eps is not None else (FD_EPS_CENTRAL if method == "central" else FD_EPS_FORWARD)
    h_vec = step_base * np.maximum(1.0, np.abs(u_vec))

    f0: Array | None = None
    if method == "forward":
        f0 = np.asarray(f(u_vec)).ravel()
        res_dtype = np.result_type(u_vec.dtype, f0.dtype)
    else:
        res_dtype = np.result_type(u_vec.dtype, np.float64)

    data = np.zeros(S.nnz, dtype=res_dtype)
    num_colors = int(np.max(colors)) + 1 if n > 0 else 0

    for color in range(num_colors):
        cols_in_color = np.flatnonzero(colors == color)
        if cols_in_color.size == 0:
            continue

        if method == "central":
            u_plus = u_vec.copy()
            u_minus = u_vec.copy()
            u_plus[cols_in_color] += h_vec[cols_in_color]
            u_minus[cols_in_color] -= h_vec[cols_in_color]
            diff = np.asarray(f(u_plus)).ravel() - np.asarray(f(u_minus)).ravel()
            scale = 2.0
        else:
            assert f0 is not None
            u_plus = u_vec.copy()
            u_plus[cols_in_color] += h_vec[cols_in_color]
            diff = np.asarray(f(u_plus)).ravel() - f0
            scale = 1.0

        for col in cols_in_color:
            start, end = S.indptr[col], S.indptr[col + 1]
            rows = S.indices[start:end]
            data[start:end] = diff[rows] / (scale * h_vec[col])

    J_csc = sp.csc_matrix((data, S.indices.copy(), S.indptr.copy()), shape=(m, n))
    return J_csc.tocsr()


def directional_jvp(
    f: Callable[[Array], Array],
    u: Array,
    v: Array,
    eps: float = FD_EPS_CENTRAL,
) -> Array:
    """
    Approximate the Jacobian-vector product ``J(u) v`` via central differences.

    Parameters
    ----------
    f
        Function ``R^n -> R^m``.
    u
        Base point.
    v
        Direction vector.
    eps
        Base step size.

    Returns
    -------
    Array
        Approximation of ``J(u) v``.
    """
    v_arr = np.asarray(v)
    v_norm = float(np.linalg.norm(v_arr))
    if v_norm == 0.0:
        return np.zeros_like(np.asarray(f(u)))
    h = eps * max(1.0, float(np.linalg.norm(u))) / v_norm
    return cast(Array, (np.asarray(f(u + h * v_arr)) - np.asarray(f(u - h * v_arr))) / (2.0 * h))


def directional_d2f(
    f: Callable[[Array], Array],
    u: Array,
    v1: Array,
    v2: Array,
    eps: float = 1e-4,
) -> Array:
    """
    Approximate the second directional derivative ``D^2 F(u)[v1, v2]``.

    Uses the 4-point central mixed-derivative stencil.

    Parameters
    ----------
    f
        Function ``R^n -> R^m``.
    u
        Base point.
    v1, v2
        Direction vectors.
    eps
        Base step size.

    Returns
    -------
    Array
        Approximation of ``D^2 F(u)[v1, v2]``.
    """
    v1_arr = np.asarray(v1)
    v2_arr = np.asarray(v2)
    n1 = float(np.linalg.norm(v1_arr))
    n2 = float(np.linalg.norm(v2_arr))
    if n1 == 0.0 or n2 == 0.0:
        return np.zeros_like(np.asarray(f(u)))
    scale = max(1.0, float(np.linalg.norm(u)))
    h1 = eps * scale / n1
    h2 = eps * scale / n2
    f_pp = np.asarray(f(u + h1 * v1_arr + h2 * v2_arr))
    f_pm = np.asarray(f(u + h1 * v1_arr - h2 * v2_arr))
    f_mp = np.asarray(f(u - h1 * v1_arr + h2 * v2_arr))
    f_mm = np.asarray(f(u - h1 * v1_arr - h2 * v2_arr))
    return cast(Array, (f_pp - f_pm - f_mp + f_mm) / (4.0 * h1 * h2))


def directional_d3f(
    f: Callable[[Array], Array],
    u: Array,
    v1: Array,
    v2: Array,
    v3: Array,
    eps: float = 1e-3,
) -> Array:
    """
    Approximate the third directional derivative ``D^3 F(u)[v1, v2, v3]``.

    Uses the 8-point central mixed-derivative stencil.

    Parameters
    ----------
    f
        Function ``R^n -> R^m``.
    u
        Base point.
    v1, v2, v3
        Direction vectors.
    eps
        Base step size.

    Returns
    -------
    Array
        Approximation of ``D^3 F(u)[v1, v2, v3]``.
    """
    v1_arr = np.asarray(v1)
    v2_arr = np.asarray(v2)
    v3_arr = np.asarray(v3)
    n1 = float(np.linalg.norm(v1_arr))
    n2 = float(np.linalg.norm(v2_arr))
    n3 = float(np.linalg.norm(v3_arr))
    if n1 == 0.0 or n2 == 0.0 or n3 == 0.0:
        return np.zeros_like(np.asarray(f(u)))
    scale = max(1.0, float(np.linalg.norm(u)))
    h1 = eps * scale / n1
    h2 = eps * scale / n2
    h3 = eps * scale / n3
    total: Array = np.zeros_like(np.asarray(f(u)), dtype=np.float64)
    for s1 in (-1.0, 1.0):
        for s2 in (-1.0, 1.0):
            for s3 in (-1.0, 1.0):
                sign = s1 * s2 * s3
                total = total + sign * np.asarray(f(u + s1 * h1 * v1_arr + s2 * h2 * v2_arr + s3 * h3 * v3_arr))
    return cast(Array, total / (8.0 * h1 * h2 * h3))


def _import_jax() -> tuple[Any, Any]:
    """Lazily import ``jax`` and ``jax.numpy`` with an actionable error message."""
    try:
        jax = importlib.import_module("jax")
        jnp = importlib.import_module("jax.numpy")
    except ImportError as err:
        raise ImportError(
            "JAX is required for JAXDerivativeBackend. Install the optional dependency with: pip install 'bice[jax]'"
        ) from err
    return jax, jnp


class JAXDerivativeBackend:
    """
    Optional Automatic Differentiation backend powered by JAX.

    Wraps a pure JAX function ``f(u, p)`` and provides:

    - Exact dense or graph-colored sparse Jacobians ``J(u, p)``
    - Matrix-free JVPs (``J(u, p) v``), VJPs (``w^T J(u, p)``), and
      ``scipy.sparse.linalg.LinearOperator``
    - Exact parameter derivatives ``dF/dp``
    - Exact 2nd and 3rd directional derivatives ``D^2 F[v1, v2]`` and
      ``D^3 F[v1, v2, v3]`` (used for normal forms and codim-2 continuation)

    JAX is imported lazily so ``bice`` remains usable without JAX installed.
    """

    def __init__(
        self,
        f: Callable[[Any, Any], Any],
        sparsity: Matrix | None = None,
        jit: bool = True,
        jax_module: Any | None = None,
        jnp_module: Any | None = None,
    ) -> None:
        """
        Initialize the JAXDerivativeBackend.

        Parameters
        ----------
        f
            Pure JAX-traceable function ``f(u, p) -> residual``.
        sparsity
            Optional Jacobian sparsity pattern for graph-colored sparse AD.
        jit
            Whether to JIT-compile derivative callables with ``jax.jit``.
        jax_module
            Optional injected ``jax`` module (intended for testing).
        jnp_module
            Optional injected ``jax.numpy`` module (intended for testing).
        """
        if jax_module is not None and jnp_module is not None:
            self._jax = jax_module
            self._jnp = jnp_module
        else:
            self._jax, self._jnp = _import_jax()

        self.f = f
        self.jit = jit
        self._sparsity: sp.csc_matrix | None = None
        self._colors: np.ndarray[Any, np.dtype[np.intp]] | None = None
        self._color_seeds: Any = None
        if sparsity is not None:
            self.set_sparsity(sparsity)

        wrap = self._jax.jit if self.jit else (lambda fn: fn)
        self._rhs_fn = wrap(self.f)
        self._jac_dense_fn = wrap(self._jax.jacfwd(self.f, argnums=0))
        self._df_dp_fn = wrap(self._jax.jacfwd(self.f, argnums=1))

        def _jvp_raw(u: Any, p: Any, v: Any) -> Any:
            _, tangent = self._jax.jvp(lambda x: self.f(x, p), (u,), (v,))
            return tangent

        def _vjp_raw(u: Any, p: Any, w: Any) -> Any:
            _, vjp_fun = self._jax.vjp(lambda x: self.f(x, p), u)
            return vjp_fun(w)[0]

        def _d2f_raw(u: Any, p: Any, v1: Any, v2: Any) -> Any:
            def _df_v1(x: Any) -> Any:
                _, t1 = self._jax.jvp(lambda y: self.f(y, p), (x,), (v1,))
                return t1

            _, t2 = self._jax.jvp(_df_v1, (u,), (v2,))
            return t2

        def _d3f_raw(u: Any, p: Any, v1: Any, v2: Any, v3: Any) -> Any:
            def _d2f_v1_v2(x: Any) -> Any:
                return _d2f_raw(x, p, v1, v2)

            _, t3 = self._jax.jvp(_d2f_v1_v2, (u,), (v3,))
            return t3

        self._jvp_fn = wrap(_jvp_raw)
        self._vjp_fn = wrap(_vjp_raw)
        self._d2f_fn = wrap(_d2f_raw)
        self._d3f_fn = wrap(_d3f_raw)
        self._batched_jvp_fn = wrap(self._jax.vmap(_jvp_raw, in_axes=(None, None, 0)))

    def set_sparsity(self, sparsity: Matrix) -> None:
        """
        Configure the sparsity pattern and precompute its column coloring.

        Parameters
        ----------
        sparsity
            Sparsity pattern matrix of shape ``(m, n)``.
        """
        S = sp.csc_matrix(sparsity)
        S.eliminate_zeros()
        self._sparsity = S
        self._colors = color_sparsity_pattern(S)
        n = S.shape[1]
        num_colors = int(np.max(self._colors)) + 1 if n > 0 else 0
        seeds = np.zeros((num_colors, n), dtype=np.float64)
        for color in range(num_colors):
            seeds[color, self._colors == color] = 1.0
        self._color_seeds = self._jnp.asarray(seeds)

    def rhs(self, u: Array, p: Any) -> Array:
        """Evaluate ``f(u, p)`` and return a NumPy array."""
        return np.asarray(self._rhs_fn(self._jnp.asarray(u), p))

    def jacobian(self, u: Array, p: Any) -> Matrix:
        """
        Evaluate the exact Jacobian ``dF/du`` at ``(u, p)``.

        Returns a ``scipy.sparse.csr_matrix`` via colored forward-mode JVPs
        when a sparsity pattern is configured, or a dense NumPy array otherwise.
        """
        u_j = self._jnp.asarray(u)
        if self._sparsity is None or self._colors is None:
            return np.asarray(self._jac_dense_fn(u_j, p))

        S = self._sparsity
        m, n = S.shape
        compressed = np.asarray(self._batched_jvp_fn(u_j, p, self._color_seeds))
        data = np.zeros(S.nnz, dtype=compressed.dtype)
        for col in range(n):
            color = int(self._colors[col])
            start, end = S.indptr[col], S.indptr[col + 1]
            rows = S.indices[start:end]
            data[start:end] = compressed[color, rows]
        return sp.csc_matrix((data, S.indices.copy(), S.indptr.copy()), shape=(m, n)).tocsr()

    def df_dp(self, u: Array, p: Any) -> Any:
        """Evaluate the exact parameter derivative ``dF/dp`` at ``(u, p)``."""
        res = self._df_dp_fn(self._jnp.asarray(u), p)
        if isinstance(res, dict):
            return {k: np.asarray(v) for k, v in res.items()}
        return np.asarray(res)

    def jvp(self, u: Array, p: Any, v: Array) -> Array:
        """Evaluate the exact Jacobian-vector product ``J(u, p) v``."""
        return np.asarray(self._jvp_fn(self._jnp.asarray(u), p, self._jnp.asarray(v)))

    def vjp(self, u: Array, p: Any, w: Array) -> Array:
        """Evaluate the exact vector-Jacobian product ``w^T J(u, p)``."""
        return np.asarray(self._vjp_fn(self._jnp.asarray(u), p, self._jnp.asarray(w)))

    def d2f(self, u: Array, p: Any, v1: Array, v2: Array) -> Array:
        """Evaluate the exact 2nd directional derivative ``D^2 F(u, p)[v1, v2]``."""
        return np.asarray(self._d2f_fn(self._jnp.asarray(u), p, self._jnp.asarray(v1), self._jnp.asarray(v2)))

    def d3f(self, u: Array, p: Any, v1: Array, v2: Array, v3: Array) -> Array:
        """Evaluate the exact 3rd directional derivative ``D^3 F(u, p)[v1, v2, v3]``."""
        return np.asarray(
            self._d3f_fn(
                self._jnp.asarray(u),
                p,
                self._jnp.asarray(v1),
                self._jnp.asarray(v2),
                self._jnp.asarray(v3),
            )
        )

    def linear_operator(self, u: Array, p: Any) -> spla.LinearOperator:
        """
        Return a matrix-free ``LinearOperator`` representing ``J(u, p)``.

        Supports both ``matvec`` (via JVP) and ``rmatvec`` (via VJP).
        """
        u_arr = np.asarray(u)
        n = u_arr.size
        return spla.LinearOperator(
            shape=(n, n),
            matvec=lambda v: self.jvp(u_arr, p, np.asarray(v)),
            rmatvec=lambda w: self.vjp(u_arr, p, np.asarray(w)),
            dtype=np.float64,
        )


def fornberg_weights(x: ArrayLike, x0: float = 0.0, n: int = 1) -> RealArray:
    """
    Compute finite-difference weights for the ``n``-th derivative at ``x0``.

    Implements Fornberg's (1988) algorithm for arbitrary (possibly non-uniform)
    1D grids ``x`` using only NumPy, removing the need for ``numdifftools``.

    Parameters
    ----------
    x
        1D array of grid node locations.
    x0
        Point at which to approximate the derivative.
    n
        Derivative order (``n >= 0``).

    Returns
    -------
    RealArray
        1D array of weights ``w`` of length ``len(x)`` such that
        ``sum_i w[i] * f(x[i]) ≈ f^(n)(x0)``.
    """
    pts = np.asarray(x, dtype=np.float64).ravel()
    m = pts.size - 1
    if n < 0 or n > m:
        raise ValueError(f"Derivative order n={n} must satisfy 0 <= n <= len(x)-1 ({m}).")
    c = np.zeros((m + 1, n + 1), dtype=np.float64)
    c1 = 1.0
    c4 = pts[0] - x0
    c[0, 0] = 1.0
    for i in range(1, m + 1):
        mn = min(i, n)
        c2 = 1.0
        c5 = c4
        c4 = pts[i] - x0
        for j in range(i):
            c3 = pts[i] - pts[j]
            c2 *= c3
            if j == i - 1:
                for k in range(mn, 0, -1):
                    c[i, k] = c1 * (k * c[i - 1, k - 1] - c5 * c[i - 1, k]) / c2
                c[i, 0] = -c1 * c5 * c[i - 1, 0] / c2
            for k in range(mn, 0, -1):
                c[j, k] = (c4 * c[j, k] - k * c[j, k - 1]) / c3
            c[j, 0] = c4 * c[j, 0] / c3
        c1 = c2
    return np.asarray(c[:, n], dtype=np.float64)
