# 11. Risks and Technical Debt

This section tracks **longer-term architectural risks and structural technical debt**. Concrete bugs and near-term improvements are tracked directly in [GitHub Issues](https://github.com/simon123h/bice/issues) rather than duplicated here.

## 11.1 Remaining Risks

- **Extreme-Scale 3D PDE Preconditioning**: While `bice` provides matrix-free Krylov solvers (`KrylovLinearSolver`, `KrylovBorderedLinearSolver`) and pluggable sparse backends (`umfpack`, `pardiso`, `petsc`, `amg`), users tackling very large 3D PDEs still need to supply problem-specific preconditioners for fast convergence.
- **Core Scientific Stack Drift**: Although `numdifftools` has been removed and `findiff`/`matplotlib` are optional extras (ADR 008), upstream changes in `numpy` or `scipy` (including typing stubs) can still impact sparse linear algebra and CI.
- **Unexercised Optional Backends in Default CI**: Optional adapters (`jax`, `h5py`, `zarr`, `pypardiso`, `scikit-umfpack`, `petsc4py`, `pyamg`) are lazily imported and gracefully skipped when absent, meaning regressions in those integrations require opt-in CI jobs or manual verification.

## 11.2 Structural Technical Debt

- **Legacy In-Place State Mutation (`Problem` API)**: The legacy `Problem` / `ProblemHistory` / `bice.plot.plot_problem` API still temporarily mutates `self.u` and parameter attributes in place. New code and external integrations should prefer the functional `ContinuationProblem` API.
- **Legacy `BifurcationConstraint` & Deprecated `.plot()` Shims**: `BifurcationConstraint` remains for backward compatibility alongside the newer minimally augmented codim-1/codim-2 solvers (`bice.continuation.codim1`, `codim2`), and deprecated `.plot()` wrappers remain on core/continuation classes (ADR 008) pending a future major release cleanup.
- **Built-in Fallback Discretization Limits**: Per ADR 006, `FiniteDifferencesEquation` is kept as a lightweight 1D/2D fallback rather than expanded to 3D or general inhomogeneous multi-D BCs, and `VolumeConstraint.jacobian()` only implements 1D trapezoidal quadrature weights.
- **Per-Step In-Memory `Solution.data` in Legacy `Problem`**: While `CheckpointPolicy` and pickle-free `save_diagram()` (HDF5/Zarr/NPZ+JSON) are available, `Problem.continuation_step()` still stores full `problem.save()` dictionaries inside each `Solution` object in RAM by default.
