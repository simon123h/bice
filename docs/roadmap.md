# Roadmap

This document outlines the strategic roadmap for evolving **_bice_** into a modern, high-performance Python continuation and bifurcation analysis engine competitive with established tools such as **AUTO-07p**, **pde2path**, **BifurcationKit.jl**, **PyCont-Lite**, and the non-FEM continuation capabilities of **pyoomph**.

## Vision & Scope

- **Core Focus**: Robust numerical continuation, stability analysis, bifurcation detection/localization, normal forms, branch switching, codim-2 tracking, and periodic orbit analysis for ODEs, DAEs, and spatially discretized PDEs.
- **Discretization-Agnostic Core**: Built-in finite-difference and pseudospectral helpers remain first-class for rapid prototyping, while Finite Element Method (FEM) discretization stays explicitly out of scope. Instead, _bice_ aims to expose a clean protocol-based core so external solvers (**FEniCSx**, **Firedrake**, **scikit-fem**, **Dedalus**, **JAX**, custom C++/Cython codes) can plug directly into _bice_'s continuation engine.
- **Active Execution Tracking**: Concrete bugs and near-term tasks are tracked via [GitHub Milestones & Issues](https://github.com/simon123h/bice/issues).

## Phased Overview

```{mermaid}
flowchart TD
    P1["Phase 1: Trustworthy Core & Decoupled Architecture"]
    P2["Phase 2: Codim-1 & Codim-2 Bifurcation Analysis"]
    P3["Phase 3: Periodic Orbits & Floquet Stability"]
    P4["Phase 4: Scale, Persistence & Ecosystem"]

    P1 --> P2
    P1 --> P3
    P2 --> P3
    P2 --> P4
    P3 --> P4
```

---

## Phase 1: Trustworthy Core & Decoupled Architecture

Establish numerical correctness, solver consistency, and clean interfaces that unlock automatic differentiation and external discretizations.

- **Numerical Correctness & Solver Consistency**:
  - Consistent residual and step-size convergence criteria across Newton and continuation solvers.
  - Proper rank-1 Jacobian handling (Sherman-Morrison) for deflated continuation.
  - Consistent mass-matrix (`M du/dt = rhs(u)`) handling across all time steppers for DAE / constrained problems.
  - Bordered linear solvers (Keller's bordering algorithm / Sherman-Morrison-Woodbury) for pseudo-arclength and augmented systems so sparse LU fill-in is preserved.
- **Fast & Exact Derivatives**:
  - Sparse Jacobian graph coloring for finite-difference Jacobians (eliminating dense `O(N²)` assembly).
  - Optional Automatic Differentiation (AD) backend (e.g., JAX) providing exact sparse `J(u)`, exact parameter derivatives `∂F/∂p`, matrix-free JVPs/VJPs, and higher-order directional derivatives (`D²F`, `D³F`).
- **Decoupled Protocol API & First-Class Parameters**:
  - Functional/protocol `ContinuationProblem` interface alongside the existing `Problem`/`Equation` OOP layer.
  - Explicit parameter container/lens replacing reflection-based `(obj, "attr")` mutation, cleanly supporting multi-parameter continuation and AD.

---

## Phase 2: Codim-1 & Codim-2 Bifurcation Analysis

Deliver complete, reliable equilibrium bifurcation analysis matching AUTO-07p, pde2path, and BifurcationKit.jl.

- **Reliable Stability & Detection**:
  - Cayley-transform and multi-shift Arnoldi eigensolvers to reliably capture rightmost eigenvalues (including high-frequency Hopf pairs missed by `sigma=0` shift-invert).
  - Deterministic eigensolver starting vectors and clean DAE / continuous-symmetry zero-eigenvalue filtering.
  - Proper test functions distinguishing **Fold (LP)**, **Branch Point (BP)**, and **Hopf (HB)** bifurcations.
- **Localization, Normal Forms & Automatic Branch Switching (aBS)**:
  - Minimally augmented (bordered, `O(N)`) systems (Govaerts / Griewank-Reddien) for quadratic convergence onto LP, BP, and HB points.
  - Normal form coefficients via 2nd/3rd directional derivatives: classify Fold, Transcritical, Pitchfork (super/subcritical), and First Lyapunov Coefficient `ℓ₁` at Hopf points.
  - Automatic branch switching at simple BPs, high-multiplicity / equivariant BPs (Lyapunov-Schmidt / algebraic bifurcation equations for 2D/3D pattern formation), and Hopf points (direct initialization of periodic orbits).
- **Codimension-2 Continuation**:
  - Two-parameter continuation of **Fold (LP)**, **Hopf (HB)**, and **Branch Point / Pitchfork (BP)** curves.
  - Detection of codim-2 singularities: **Cusp (CP)**, **Bogdanov-Takens (BT)**, **Bautin / Generalized Hopf (GH)**, **Zero-Hopf (ZH)**, and **Hopf-Hopf (HH)**.

---

## Phase 3: Periodic Orbits & Floquet Stability

Bring limit-cycle continuation and stability analysis to production quality for both ODEs and PDEs.

- **Discretization Schemes**:
  - **Orthogonal collocation on Gauss-Legendre points** with adaptive mesh redistribution (for high accuracy on stiff relaxation oscillations and near-homoclinic orbits).
  - **Multiple shooting** (matrix-free, paired with ODE integrators) for large PDEs where space-time Jacobians are prohibitive.
  - **Fourier / Harmonic Balance** for smooth orbits near Hopf points.
- **Numerically Stable Floquet Multipliers**:
  - Condensed QR / periodic Schur decomposition for collocation and matrix-free Arnoldi on the Poincaré map for shooting (avoiding unstable products of raw Jacobians).
- **Cycle Bifurcations & Continuation**:
  - Detection and branch switching at **Fold of Cycles (LPC)**, **Period-Doubling (PD)**, **Branch Point of Cycles (BPC)**, and **Neimark-Sacker / Torus (NS)** points.
  - Two-parameter continuation of LPC, PD, and NS curves.

---

## Phase 4: Scale, Persistence & Ecosystem

Enable large-scale 2D/3D PDE workflows, external ecosystem integration, and reproducible scientific benchmarks.

- **Large-Scale Linear Algebra**:
  - Matrix-free Krylov-first execution across Newton, bordered linear solvers, and eigensolvers with user-supplied preconditioners.
  - Optional high-performance sparse backends (`scikit-umfpack`, `pypardiso`, `petsc4py` / MUMPS, `pyamg`).
  - General continuous-symmetry phase constraints (freezing method for 2D/3D translations, `SO(2)` rotations, and general Lie-group generators).
- **Observables & Storage**:
  - User-defined multi-observable recorders replacing single scalar `norm()`.
  - Configurable checkpointing and disk-backed serialization (HDF5 / Zarr) for large PDE continuation runs.
- **Ecosystem & Benchmarks**:
  - Integration guides and examples with **FEniCSx**, **Dedalus**, and **JAX**.
  - Verified benchmark gallery reproducing canonical literature results (1D/2D Swift-Hohenberg snaking & hexagons, 1D/2D Brusselator Turing/Hopf, FitzHugh-Nagumo traveling waves, Cahn-Hilliard / Thin-Film with constraints, Lorenz / Hodgkin-Huxley periodic orbits & codim-2 diagrams).
