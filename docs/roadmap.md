# Roadmap

This document outlines the strategic roadmap for evolving **_bice_** into a modern, high-performance Python continuation and bifurcation analysis engine competitive with established tools such as **AUTO-07p**, **pde2path**, **BifurcationKit.jl**, **PyCont-Lite**, and the non-FEM continuation capabilities of **pyoomph**.

## Vision & Scope

- **Headless-First Numerics Core**: _bice_ is designed first and foremost as a headless, scriptable, HPC-friendly continuation and bifurcation library. Existing lightweight `matplotlib` plotting helpers remain available for quick inspection, but long-term visualization and interactive controls belong outside the solver core (either as optional extras or inside the companion UI package).
- **Separate Web-Based UI Suite**: Once the headless numerical core, multi-observable recorders, and disk-backed diagram formats are mature, a full-featured interactive web UI suite (Vue 3 Composition API + TypeScript over a thin local API/WebSocket layer) will be built as a separate companion package on top of _bice_.
- **Core Capabilities**: Robust numerical continuation, stability analysis, bifurcation detection/localization, normal forms, branch switching, codim-2 tracking, and periodic orbit analysis for ODEs, DAEs, and spatially discretized PDEs.
- **Focused Core, Pluggable Supporting Ecosystem**: _bice_ concentrates strictly on doing continuation, stability, bifurcation analysis, normal forms, and periodic-orbit methods well. Non-core supporting concerns—**spatial discretization** (FEM, spectral, FV, complex FD meshes) and **general-purpose ODE/DAE time-stepping**—are offloaded to specialized external libraries via thin, library-agnostic protocols and adapters without committing to any single library (e.g., **FEniCSx**, **Firedrake**, **scikit-fem**, **Dedalus**, `findiff` for discretization; `scipy.integrate`, **Diffrax**, **SUNDIALS/Assimulo** for time integration; **JAX** for AD). Existing `bice.pde` and `bice.time_steppers` remain as lightweight built-in fallbacks for quick prototyping rather than expanding into standalone PDE/ODE frameworks.
- **Active Execution Tracking**: Concrete bugs and near-term tasks are tracked via [GitHub Milestones & Issues](https://github.com/simon123h/bice/issues).

## Phased Overview

```{mermaid}
flowchart TD
    P1["Phase 1: Trustworthy Core & Decoupled Architecture (Done)"]
    P15["Phase 1.5: Test & Benchmark Safety Net (Done)"]
    P2["Phase 2: Codim-1 & Codim-2 Bifurcation Analysis (Done)"]
    P3["Phase 3: Periodic Orbits & Floquet Stability (Done)"]
    P4["Phase 4: Scale, Persistence & Ecosystem (Done)"]
    P5["Phase 5: Companion Web UI Suite (Vue 3 + TypeScript)"]

    P1 --> P15
    P15 --> P2
    P15 --> P3
    P2 --> P3
    P2 --> P4
    P3 --> P4
    P4 --> P5
```

---

## Phase 1: Trustworthy Core & Decoupled Architecture *(Completed)*

Establish numerical correctness, solver consistency, and clean interfaces that unlock automatic differentiation and external discretizations.

- **Numerical Correctness & Solver Consistency**:
  - Absolute residual norm and step-size convergence criteria across Newton and continuation solvers.
  - Corrected rank-1 Jacobian and Sherman-Morrison deflated Newton solve.
  - Consistent mass-matrix (`M du/dt = rhs(u)`) handling across all time steppers for DAE / constrained problems, plus BDF2 factor fix.
  - Corrected Crank-Nicolson monodromy propagator, matrix-free `monodromy_operator`, complex Floquet multipliers, and non-uniform Fornberg periodic `ddt`.
  - Bordered linear solvers (`KellerBorderedLinearSolver` with fold fallback) for pseudo-arclength and augmented systems.
- **Fast & Exact Derivatives**:
  - Curtis-Powell-Reid sparse Jacobian graph coloring (`O(bandwidth)` FD evaluations).
  - Optional JAX Automatic Differentiation backend (`bice[jax]`) providing exact colored sparse `J(u)`, exact `∂F/∂p`, matrix-free JVPs/VJPs, and higher-order directional derivatives (`D²F`, `D³F`).
- **Decoupled Protocol API & First-Class Parameters**:
  - `ContinuationProblemProtocol`, functional `ContinuationProblem` (including `ContinuationProblem.from_jax`), and `ParameterSet` / `ParameterLens` abstractions.

---

## Phase 1.5: Test & Benchmark Safety Net *(Completed)*

Build high-confidence unit and analytical integration test coverage across existing modules before undertaking heavy Phase 2 and Phase 3 refactoring.

- **Core Unit & Characterization Coverage (target ~85–90%+)**:
  - `FiniteDifferencesEquation`: 1D & 2D operators, all BCs (`PeriodicBC`, `DirichletBC`, `NeumannBC`, `RobinBC`, `NoBoundaryConditions`), mesh `adapt()`, and `save()`/`load()`.
  - `PseudospectralEquation`: 1D/2D/3D spectral differentiation (`fft` and `rfft`).
  - `ConstraintEquation`: FD-verified analytical Jacobians for `VolumeConstraint` (fixed & conserved, single & multi-variable) and `TranslationConstraint`.
  - `Problem`, `Solution`, `Branch`, `BifurcationDiagram`: persistence roundtrips, stability/Hopf tagging, `locate_bifurcation()`, `switch_branch()`.
  - `LyapunovExponentCalculator`: verification against analytical linear/chaotic systems.
- **Analytical Integration Benchmarks**:
  - Pitchfork normal form (`r u - u^3 = 0`): BP detection at `r = 0`, branch switching, exact branches.
  - Bratu-Gelfand 1D BVP (`u'' + λ e^u = 0`): fold detection at `λ_c ≈ 3.51383`.
  - Stuart-Landau / Brusselator Hopf & periodic-orbit benchmarks.
  - 2D PDE steady-state continuation using sparse colored FD.

---

## Phase 2: Codim-1 & Codim-2 Bifurcation Analysis *(Completed)*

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

## Phase 3: Periodic Orbits & Floquet Stability *(Completed)*

Bring limit-cycle continuation and stability analysis to production quality for both ODEs and PDEs.

- **Discretization Schemes**:
  - **Orthogonal collocation on Gauss-Legendre points** with adaptive mesh redistribution (for high accuracy on stiff relaxation oscillations and near-homoclinic orbits).
  - **Multiple shooting** (matrix-free, via a pluggable **Time-Integrator Adapter Protocol** supporting `scipy.integrate`, **Diffrax**, **SUNDIALS**, or lightweight built-in fallbacks) for large PDEs where space-time Jacobians are prohibitive.
  - **Fourier / Harmonic Balance** for smooth orbits near Hopf points.
- **Numerically Stable Floquet Multipliers**:
  - Condensed QR / periodic Schur decomposition for collocation and matrix-free Arnoldi on the Poincaré map for shooting (avoiding unstable products of raw Jacobians).
- **Cycle Bifurcations & Continuation**:
  - Detection and branch switching at **Fold of Cycles (LPC)**, **Period-Doubling (PD)**, **Branch Point of Cycles (BPC)**, and **Neimark-Sacker / Torus (NS)** points.
  - Two-parameter continuation of LPC, PD, and NS curves.

---

## Phase 4: Scale, Persistence & Ecosystem *(Completed)*

Enable large-scale 2D/3D PDE workflows, external ecosystem integration, and clean interfaces for downstream visualization.

- **Large-Scale Linear Algebra**:
  - Matrix-free Krylov-first execution across Newton, bordered linear solvers, and eigensolvers with user-supplied preconditioners.
  - Optional high-performance sparse backends (`scikit-umfpack`, `pypardiso`, `petsc4py` / MUMPS, `pyamg`).
  - General continuous-symmetry phase constraints (freezing method for 2D/3D translations, `SO(2)` rotations, and general Lie-group generators).
- **Observables, Events & Storage**:
  - User-defined multi-observable recorders replacing single scalar `norm()`.
  - Configurable checkpointing, structured step-event hooks, and disk-backed serialization (HDF5 / Zarr + JSON metadata) enabling both HPC workflows and external UI consumption.
  - Decouple/optionalize `matplotlib` plotting from the headless core; keep `core`, `pde`, and `time_steppers` in the single `bice` package (guarded by `pytest-archon` boundary tests) and expose `bice[pde]` / `bice[plot]` as optional extras rather than separate PyPI packages.
- **Ecosystem, Demos & Test Coverage**:
  - Pluggable adapter guides and runnable interoperability demos/tests for external discretizations (**FEniCSx**, **Firedrake**, **scikit-fem**, **Dedalus**, `findiff`), time integrators (**SciPy**, **Diffrax**), and AD (**JAX**).
  - Broad mathematical feature integration tests covering codim-1/codim-2 singularities (CP, BT, GH, ZH, HH), normal forms, automatic branch switching, and periodic-orbit collocation/shooting/Floquet bifurcations (LPC, PD, BPC, NS).
  - Executable headless smoke tests in CI for `src/bice/demos/` to prevent demo rot.
  - Verified benchmark gallery reproducing canonical literature results (1D/2D Swift-Hohenberg snaking & hexagons, 1D/2D Brusselator Turing/Hopf, FitzHugh-Nagumo traveling waves, Cahn-Hilliard / Thin-Film with constraints, Lorenz / Hodgkin-Huxley periodic orbits & codim-2 diagrams).

---

## Phase 5: Companion Web UI Suite *(Separate Repository)*

Build a rich, interactive localhost web application on top of _bice_'s headless engine and persisted diagram format—without adding frontend/web-server dependencies or tooling to the core library repository.

- **Stage 0 — True Headless Core & Packaging Boundary *(Completed)***: Minimal core dependencies (`numpy`, `scipy` only), pure-NumPy `fornberg_weights`, extracted optional `bice.plot` subpackage with deprecated `.plot()` compatibility shims, and `pytest-archon` boundary rules.
- **Architecture**: Separate sibling repository (e.g., `bice-ui`) containing the thin local API/WebSocket server and **Vue 3 (Composition API) + TypeScript** app, keeping Node/frontend tooling and dependencies completely out of the core Python solver repo (which stays clean for scripts, HPC, and Jupyter notebooks).
- **Stage 1 — Interactive Diagram & Solution Explorer**: Open saved `.npz`/`.h5`/`.zarr` diagrams in the browser, interactively inspect bifurcation diagrams, multi-observables, branch trees, 1D/2D solution fields, complex eigenvalue spectra, and eigenmodes.
- **Stage 2 — Live Continuation Studio**: Interactive run control (start/pause/reverse continuation, adjust `ds` and solver settings, trigger branch switching from clicked BP/HP/PD points, and stream live `ContinuationEvent` payloads over WebSockets).
