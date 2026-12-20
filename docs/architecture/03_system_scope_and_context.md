# 3. System Scope and Context

## 3.1 Business Context

The system context shows how _bice_'s focused continuation core interacts with users and pluggable external ecosystems.

```{mermaid}
graph LR
    User["User / Researcher"] -->|"Scripts, Notebooks, HPC Jobs"| Bice["bice (Headless Continuation Core)"]
    UI["Companion Web UI (Vue 3 + TS, separate)"] -.->|"Reads Artifacts / Local API"| Bice

    Bice -->|"Core Numerics"| NumPy["NumPy / SciPy"]
    Bice -.->|"Pluggable Discretization"| Disc["External Discretizers (FEniCSx, Firedrake, scikit-fem, Dedalus, findiff)"]
    Bice -.->|"Pluggable Time-Stepping"| ODE["External Integrators (scipy.integrate, Diffrax, SUNDIALS)"]
    Bice -.->|"Pluggable AD & Solvers"| AD["Optional AD & Sparse Backends (JAX, UMFPACK, PARDISO, PETSc)"]
```

### In Scope (Core Responsibilities)
- Parameter continuation (pseudo-arclength, natural, deflated, multi-parameter).
- Bordered and matrix-free linear algebra tailored to continuation and augmented systems.
- Stability analysis (eigenvalue problems, Cayley/shift-invert transforms, Floquet multipliers).
- Bifurcation detection, localization, normal forms, automatic branch switching, and codim-2 tracking.
- Periodic-orbit continuation (collocation, shooting via pluggable integrators, harmonic balance).
- Serializable diagram/branch persistence and structured step-event hooks.

### Out of Scope / Offloaded via Pluggable Adapters
- **Full Spatial Discretization Frameworks**: FEM, complex 2D/3D meshing, and specialized spectral/FV libraries are delegated to external tools (e.g., FEniCSx, Firedrake, scikit-fem, Dedalus). Existing `bice.pde` modules remain lightweight fallbacks for quick 1D/2D prototyping rather than competing PDE frameworks.
- **General-Purpose ODE/DAE Time-Stepping Suites**: Production time integration (e.g., for initial transients or multiple shooting) should interface with mature libraries (`scipy.integrate`, Diffrax, SUNDIALS/Assimulo) through a thin pluggable integrator protocol. Existing `bice.time_steppers` serve as lightweight fallbacks.
- **Rich Interactive GUI**: Lives in a separate companion web UI package (Vue 3 + TypeScript) consuming _bice_'s headless API and saved artifacts.

## 3.2 Technical Context

_bice_ is a pure-Python headless library built on NumPy and SciPy with optional extras (such as `bice[jax]`). Users integrate it into Python scripts, Jupyter notebooks, HPC batch pipelines, or connect external simulation codes via `ContinuationProblemProtocol` and `ContinuationProblem`.
