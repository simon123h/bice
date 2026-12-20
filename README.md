# BICE

[![CI-Checks](https://github.com/simon123h/bice/actions/workflows/checks.yml/badge.svg)](https://github.com/simon123h/bice/actions)
[![CI-Docs](https://github.com/simon123h/bice/actions/workflows/docs.yml/badge.svg)](https://github.com/simon123h/bice/actions)
[![codecov](https://codecov.io/gh/simon123h/bice/branch/main/graph/badge.svg?token=XGO94FUCSH)](https://codecov.io/gh/simon123h/bice)
[![PyPI - Version](https://img.shields.io/pypi/v/bice)](https://pypi.org/project/bice/)
[![PyPI - Downloads](https://img.shields.io/pypi/dm/bice)](https://pypi.org/project/bice/)
[![PyPI - Python Version](https://img.shields.io/pypi/pyversions/bice)](https://pypi.org/project/bice/)
[![Lines of Code](https://img.shields.io/endpoint?url=https%3A%2F%2Ftokei.kojix2.net%2Fbadge%2Fgithub%2Fsimon123h%2Fbice%2Flines)](https://github.com/simon123h/bice)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

A numerical path continuation software written in Python.

## Example

Example of a bifurcation diagram with snaking in the Swift-Hohenberg equation obtained with _bice_, see the [corresponding SHE demo](src/bice/demos/notebooks/she.ipynb).
<img src="src/bice/demos/SHE/sample.svg" alt="Sample bifurcation diagram with snaking" width="900"/>

## Installation

To install the latest published version from PyPI simply execute:

```bash
pip3 install bice
```

If you instead want to install the package locally, e.g. for development purposes, you may download the latest version from this git and install it using:

```bash
git clone https://github.com/simon123h/bice
pip3 install -e bice/
```

in any directory of your choice.

### Development Setup

To set up a local development environment with all dependencies, it is recommended to use a virtual environment:

#### Linux / macOS

```bash
# Create a virtual environment
python3 -m venv venv

# Activate the virtual environment
source venv/bin/activate

# Install the package in editable mode with development dependencies
pip install -e ".[dev]"
```

#### Windows

```powershell
# Create a virtual environment
python -m venv venv

# Activate the virtual environment
.\venv\Scripts\Activate.ps1

# Install the package in editable mode with development dependencies
pip install -e ".[dev]"
```

### Requirements

The software depends on Python 3 and the following third-party packages:
`numpy`, `scipy`, `matplotlib`, `findiff`, and `numdifftools`.
All will be installed automatically when installing `bice`.

## Tutorials

We have first tutorials!

- [Heat equation tutorial](src/bice/demos/notebooks/heat_eq.ipynb): a simple tutorial on how to use bice to implement a first partial differential equation and perform a time simulation of it.
- [Swift-Hohenberg equation tutorial](src/bice/demos/notebooks/she.ipynb): a simple tutorial on how to use bice's path continuation capabilities.
- [Predator-prey model tutorial](src/bice/demos/notebooks/lve.ipynb): an introduction into the continuation of periodic orbits.

More will follow soon.

Meanwhile you can check out the less documented [demos](src/bice/demos/).

## Documentation

Click here for the
[online version of the documentation](https://simon123h.github.io/bice).

### Building the documentation locally

The documentation can be generated locally with:

```bash
nox -s docs
```

The documentation can then be found in the folder `docs`.

You will need to have the development dependencies installed:

```bash
pip3 install -e ".[dev]"
```

### Running Checks

To ensure code quality, you can run the following commands locally:

```bash
# Using nox (recommended, handles its own environments)
nox -s lint
nox -s type_check
nox -s test

# Or manually in your active environment:
# Linting and formatting
ruff check .
ruff format .

# Type checking
mypy src/bice

# Tests
pytest tests/
```

For more details, see [CONTRIBUTING.md](CONTRIBUTING.md).
