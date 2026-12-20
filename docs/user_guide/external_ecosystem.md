# External Ecosystem & Adapters

`bice` is designed as a **headless-first continuation and bifurcation engine** (ADR 005 & ADR 006). Rather than locking you into a single discretization or time-stepping library, it exposes small, library-agnostic protocols so you can plug in external tools directly.

```{mermaid}
flowchart LR
    EXT_DISC["External Discretization\n(scipy.sparse, scikit-fem, FEniCSx, Dedalus, findiff)"]
    EXT_TIME["External Time Integrator\n(scipy.integrate, Diffrax, SUNDIALS)"]
    EXT_AD["Automatic Differentiation\n(JAX)"]
    CORE["bice Core Engine\n(ContinuationProblem, Codim-1/2, Collocation, Shooting, Krylov)"]
    OUT["Outputs\n(save_diagram HDF5/Zarr/NPZ, ContinuationEvent JSON)"]

    EXT_DISC -->|"F(u, p), J(u, p), sparsity"| CORE
    EXT_TIME -->|"TimeIntegratorProtocol"| CORE
    EXT_AD -->|"ContinuationProblem.from_jax"| CORE
    CORE --> OUT
```

## 1. Custom Discretizations via `ContinuationProblem`

Any library that can evaluate a residual vector `F(u, p) -> ndarray` (and optionally a sparse/dense Jacobian `J(u, p)` or sparsity pattern) works directly with `bice` without subclassing `Equation` or `Problem`.

### Sparse Finite Differences (`scipy.sparse` / `findiff`)

Pass a CSR/CSC `sparsity` matrix to enable Curtis-Powell-Reid graph-colored finite-difference Jacobians in `O(bandwidth)` evaluations:

```python
import numpy as np
import scipy.sparse as sp
from bice import ContinuationProblem, ParameterSet
from bice.continuation import locate_hopf

N = 32
dx = 1.0 / (N + 1)
L = sp.diags([np.ones(N - 1), -2.0 * np.ones(N), np.ones(N - 1)], [-1, 0, 1], format="csr") / dx**2


def rhs(u, p: ParameterSet):
    return L.dot(u) + p["lam"] * np.exp(u)


prob = ContinuationProblem(
    F=rhs,
    u0=np.zeros(N),
    params=ParameterSet(lam=0.5),
    param="lam",
    sparsity=L,
)
```

See runnable demos:
- `src/bice/demos/interop_brusselator_pde.py` (external `scipy.sparse` PDE, Hopf localization & 2-parameter curve)
- `src/bice/demos/interop_matrix_free_krylov.py` (matrix-free `LinearOperator`, `KrylovLinearSolver`, `KrylovBorderedLinearSolver`)

### Finite Elements (`scikit-fem`, `FEniCSx`, `Firedrake`)

Wrap assembly in a thin function returning a NumPy array for `F(u, p)` and a `scipy.sparse` matrix (or `LinearOperator`) for `J(u, p)`:

```python
# Pattern for scikit-fem / FEniCSx / Firedrake
def residual(u: np.ndarray, params: dict[str, float]) -> np.ndarray:
    set_fem_vector(u_func, u)
    set_fem_params(params)
    return assemble_residual_numpy(u_func)


def jacobian(u: np.ndarray, params: dict[str, float]) -> sp.csr_matrix:
    set_fem_vector(u_func, u)
    set_fem_params(params)
    return assemble_jacobian_scipy_csr(u_func)


prob = ContinuationProblem(
    F=residual,
    J=jacobian,
    u0=get_fem_vector(u_func),
    params={"mu": 0.1},
    param="mu",
)
```

For large 2D/3D meshes, combine this with:
- `KrylovLinearSolver` / `KrylovBorderedLinearSolver` (with your own preconditioner `M`)
- `register_sparse_backend("my_solver", solver_fn)` or optional backends (`umfpack`, `pardiso`, `petsc`, `amg`)
- `EigenSolver.solve(J_op, k=...)` with a matrix-free `LinearOperator`

### Spectral Methods (`Dedalus`)

Evaluate the nonlinear residual in physical/spectral space using your Dedalus fields, return the flattened state vector from `F(u, p)`, and optionally supply a matrix-free JVP as a `LinearOperator` for `KrylovLinearSolver`.

## 2. External Time Integrators (`TimeIntegratorProtocol`)

`MultipleShootingProblem` accepts any object implementing `integrate(F, u0, t_span, params) -> u_final`. Built-in `ScipyIntegrator` wraps `scipy.integrate.solve_ivp`:

```python
from bice.continuation import MultipleShootingProblem, ScipyIntegrator

shooting = MultipleShootingProblem(
    F=my_ode_rhs,
    N=2,
    params={"mu": 0.25},
    param="mu",
    M=4,
    integrator=ScipyIntegrator(method="DOP853", rtol=1e-9, atol=1e-11),
)
```

To plug in **Diffrax**, **SUNDIALS/Assimulo**, or a custom GPU integrator, implement a class with a matching `integrate()` method. See `src/bice/demos/interop_scipy_continuation.py` for a complete runnable example.

## 3. Automatic Differentiation (`bice[jax]`)

Install the optional JAX extra (`pip install "bice[jax]"`) and construct a problem directly with exact colored sparse Jacobians, exact `dF/dp`, JVPs, and higher-order directional derivatives:

```python
import jax.numpy as jnp
from bice import ContinuationProblem


def f_jax(u, p):
    return jnp.asarray([p * u[0] - u[0] ** 3])


prob = ContinuationProblem.from_jax(F=f_jax, u0=jnp.array([0.5]), p0=1.0)
```

## 4. Headless Observables, Events & Persistence

Use `ObservableRecorder`, `EventEmitter`, `CheckpointPolicy`, and pickle-free `save_diagram` / `load_diagram` to integrate `bice` into HPC pipelines or the upcoming companion web UI:

- **Zero extra dependencies**: `.npz` (arrays + embedded JSON metadata, `allow_pickle=False`)
- **Optional `bice[storage]`**: `.h5` / `.hdf5` (`h5py`) and `.zarr` (`zarr`)
- **Structured events**: `ContinuationEvent.to_json()` for logging or WebSocket streaming.
