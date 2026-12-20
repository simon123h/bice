# 11. Risks and Technical Debt

This section tracks **longer-term architectural risks and structural technical debt**. Concrete bugs and near-term improvements scheduled for upcoming releases are tracked directly in [GitHub Issues](https://github.com/simon123h/bice/issues) rather than duplicated here.

## 11.1 Identified Risks

- **Scalability on Large 2D/3D PDEs**: Pure-Python loops in assembly/profiling routines and reliance on SciPy's default sparse direct solver (`SuperLU`) limit performance and memory scaling beyond ~10⁴ degrees of freedom unless matrix-free Krylov solvers, preconditioners, or compiled sparse backends (e.g., UMFPACK, PARDISO, PETSc/MUMPS) are introduced.
- **Stability Detection Blind Spots**: Shift-invert ARPACK around `σ = 0` targets eigenvalues nearest the origin rather than the rightmost spectrum; without a Cayley transform or multi-shift strategy, high-frequency Hopf bifurcations can go undetected during continuation.
- **Memory Growth in Long Continuation Runs**: Every `Solution` currently stores the full serialized state dictionary (`problem.save()`) in memory, which can exhaust RAM for large multi-branch 2D/3D PDE diagrams without selective checkpointing or disk-backed storage (HDF5/Zarr).
- **Dependency Ecosystem Drift**: Upstream API changes in NumPy, SciPy, `findiff`, or `numdifftools` can break sparse/differentiation integrations.

## 11.2 Structural Technical Debt

- **Tight Coupling Between Continuation Engine and Built-in Discretizations**: Constraints (e.g., `TranslationConstraint`, `VolumeConstraint`) and continuation routines inspect internal attributes of `FiniteDifferencesEquation` (`nabla`, `x`, `u_history`) rather than coding against a minimal discretization-agnostic protocol.
- **In-Place State Mutation During Inspection**: Methods such as `Problem.plot()`, `ProblemHistory.u()`, and `Problem.locate_bifurcation()` temporarily mutate `self.u` and parameter attributes in place, which complicates functional/AD workflows and makes state handling fragile on exceptions.
- **Built-in Fallback Discretization & Quadrature Limits**: Per ADR 006, `FiniteDifferencesEquation` is kept as a lightweight 1D/2D fallback rather than expanded to 3D or inhomogeneous >1D BCs (users needing those should plug in an external discretizer via `ContinuationProblem`), while `VolumeConstraint.jacobian()` currently only implements 1D trapezoidal quadrature weights.
- **Incomplete Extended-System Bifurcation Tracking**: `BifurcationConstraint` is an unfinished `2N + 1` prototype with uncalled lifecycle hooks (`actions_before_evaluation`, `actions_after_newton_solve`); it should ultimately be superseded by minimally augmented (bordered) systems for codim-1 localization and codim-2 continuation.
- **Single-Scalar Bifurcation Diagram Measure**: `Problem.norm()` returns a single float rather than supporting arbitrary user-defined multi-observable diagnostics.
