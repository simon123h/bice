# BICE — Bifurcation & Continuation Engine

**A numerical path continuation and bifurcation analysis package written in Python.**

BICE provides tools for tracking steady-state and time-periodic solution branches of nonlinear algebraic equations and evolutionary PDEs, detecting bifurcation points, and performing time-stepping simulations.

## Installation

`````{tab-set}
````{tab-item} pip
```bash
pip install bice
```
With optional JAX automatic differentiation support:
```bash
pip install "bice[jax]"
```
````

````{tab-item} uv
```bash
uv add bice
```
With optional JAX automatic differentiation support:
```bash
uv add "bice[jax]"
```
````
`````

## Key Features

````{grid} 1 1 2 2
:gutter: 3

```{grid-item-card} Path Continuation
Track solution branches of nonlinear systems $F(u, \lambda) = 0$ past fold and branch points using pseudo-arclength continuation.
```

```{grid-item-card} Bifurcation Detection
Monitor eigenvalues, detect fold/Hopf/branch points along branches, and switch branches automatically.
```

```{grid-item-card} PDEs & Time Steppers
Built-in finite-difference and pseudospectral discretizations, boundary conditions, and implicit/explicit time steppers.
```

```{grid-item-card} Fast Derivatives
Supports exact analytical Jacobians, graph-colored sparse finite differences, and optional JAX automatic differentiation.
```
````

## Quick Example

```python
import numpy as np
from bice import ContinuationProblem, ParameterSet

# Solve and continue u^2 - r = 0
prob = ContinuationProblem(
    F=lambda u, p: u**2 - p["r"],
    u0=np.array([1.0]),
    params=ParameterSet(r=1.0),
    param="r",
)

for _ in range(10):
    prob.continuation_step()
```

See the {doc}`user_guide/quickstart` to get started, or explore the {doc}`source/modules` API reference.

```{toctree}
:maxdepth: 2
:caption: Documentation

user_guide/index
source/modules
architecture/index
development/index
roadmap
```
