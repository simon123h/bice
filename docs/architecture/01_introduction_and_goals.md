# 1. Introduction and Goals

_bice_ (Bifurcation Continuation Engine) is a headless-first Python library focused on numerical path continuation and bifurcation analysis for nonlinear dynamical systems (ODEs, DAEs, and spatially discretized PDEs).

## 1.1 Requirements Overview

- **Core Focus**: Deliver accurate, competitive numerical continuation, stability analysis, bifurcation detection/localization, normal forms, branch switching, codimension-2 continuation, and periodic-orbit analysis competitive with tools such as AUTO-07p, pde2path, BifurcationKit.jl, PyCont-Lite, and the non-FEM capabilities of pyoomph.
- **Pluggable & Library-Agnostic Boundaries**: Offload non-core supporting concerns—spatial discretization, general-purpose ODE/DAE time-stepping, automatic differentiation, sparse direct/iterative solvers, and interactive UI—to specialized external libraries via minimal protocols and adapters, without locking into any single library.
- **Headless-First Design**: Work seamlessly in scripts, Jupyter notebooks, and headless HPC/cluster environments with minimal core dependencies (`numpy` and `scipy`), while exposing pickle-free persistence (`save_diagram`) and JSON event interfaces (`ContinuationEvent`) for external visualization layers (such as a separate companion Vue 3 + TypeScript web UI repository).

## 1.2 Quality Goals

- **Correctness**: Numerical algorithms must be mathematically sound and verified against analytical benchmarks.
- **Modularity & Pluggability**: Clean protocol boundaries between the continuation core and pluggable backends (discretizations, time integrators, derivative engines, linear solvers, and UIs).
- **Ease of Use**: Ergonomic Python API for scientific users, with lightweight built-in fallbacks for quick prototyping.
- **Maintainability**: Keep core scope disciplined so engineering effort stays focused on continuation and bifurcation methods.

## 1.3 Stakeholders

- Scientific researchers in physics, applied mathematics, biology, chemistry, and engineering.
- Computational scientists integrating bifurcation analysis into existing simulation codes (FEM, spectral, finite-difference, or AD-based).
- Students in nonlinear dynamics and computational science.
