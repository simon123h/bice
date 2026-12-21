# BICE

[![CI-Checks](https://github.com/simon123h/bice/actions/workflows/checks.yml/badge.svg)](https://github.com/simon123h/bice/actions)
[![CI-Docs](https://github.com/simon123h/bice/actions/workflows/docs.yml/badge.svg)](https://github.com/simon123h/bice/actions)
[![codecov](https://codecov.io/gh/simon123h/bice/branch/main/graph/badge.svg?token=XGO94FUCSH)](https://codecov.io/gh/simon123h/bice)
[![PyPI - Version](https://img.shields.io/pypi/v/bice)](https://pypi.org/project/bice/)
[![PyPI - Downloads](https://img.shields.io/pypi/dm/bice)](https://pypistats.org/packages/bice)
[![Lines of Code](https://img.shields.io/endpoint?url=https%3A%2F%2Ftokei.kojix2.net%2Fbadge%2Fgithub%2Fsimon123h%2Fbice%2Flines)](https://github.com/simon123h/bice)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

A numerical path continuation and bifurcation analysis package written in Python.

## Key Features

- **Path Continuation:** Track steady-state and time-periodic solution branches past fold and branch points via pseudo-arclength continuation.
- **Bifurcation Detection:** Monitor eigenvalues, locate fold/Hopf/branch points, and switch branches automatically.
- **PDEs & Time Steppers:** Built-in finite-difference and pseudospectral discretizations, boundary conditions, and implicit/explicit time steppers.
- **Fast Derivatives:** Supports analytical Jacobians, graph-colored sparse finite differences, and optional JAX automatic differentiation.

## Example

Example of a bifurcation diagram with snaking in the Swift-Hohenberg equation obtained with _bice_, see the [corresponding SHE demo](src/bice/demos/notebooks/she.ipynb).
<img src="src/bice/demos/SHE/sample.svg" alt="Sample bifurcation diagram with snaking" width="900"/>

### Quick Code Example

```python
import numpy as np
from bice import ContinuationProblem, ParameterSet

prob = ContinuationProblem(
    F=lambda u, p: u**2 - p["r"],
    u0=np.array([1.0]),
    params=ParameterSet(r=1.0),
    param="r",
)

for _ in range(10):
    prob.continuation_step()
```

## Installation

Install the latest published release from PyPI:

```bash
pip install bice
```

With optional JAX automatic differentiation support:

```bash
pip install "bice[jax]"
```

Or install from source for local development:

```bash
git clone https://github.com/simon123h/bice
cd bice
pip install -e ".[dev]"
# or with uv:
uv sync --extra dev
```

### Requirements

`bice` requires **Python >= 3.12** and installs `numpy`, `scipy`, `matplotlib`, `findiff`, and `numdifftools` automatically. Optional `jax` and `jaxlib` dependencies are available via the `bice[jax]` extra.

## Tutorials

- [Heat equation tutorial](src/bice/demos/notebooks/heat_eq.ipynb): implementing a PDE and performing time simulation.
- [Swift-Hohenberg equation tutorial](src/bice/demos/notebooks/she.ipynb): path continuation and snaking bifurcation diagrams.
- [Predator-prey model tutorial](src/bice/demos/notebooks/lve.ipynb): continuation of time-periodic orbits.

Additional scripts and examples are in [src/bice/demos/](src/bice/demos/).

## Documentation

Read the [online documentation](https://simon123h.github.io/bice).

### Building the documentation locally

```bash
nox -s docs
```

The generated HTML documentation will be placed in `docs/_build/html/`.

### Running Checks

```bash
# Using nox (handles its own virtual environments via uv/virtualenv)
nox -s lint
nox -s type_check
nox -s test

# Or directly in your active environment (e.g. via uv run):
ruff check .
ruff format --check .
mypy src/bice
pytest
```

For more details, see [CONTRIBUTING.md](CONTRIBUTING.md).
