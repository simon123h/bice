# 9. Architecture Decisions

## 9.1 ADR 001: Use of arc42 for Documentation

**Status**: Decided
**Context**: Project was lacking a clear architectural overview.
**Decision**: Adopt the arc42 template for documenting the system architecture in Markdown.
**Consequences**: Structured documentation that is version-controlled and rendered via Sphinx.

## 9.2 ADR 002: Mermaid for Diagrams

**Status**: Decided
**Context**: Need for diagrams in the documentation.
**Decision**: Use Mermaid.js as it allows "diagrams as code" and integrates well with Sphinx.
**Consequences**: Diagrams are text-based, version-controllable, and automatically rendered.

## 9.3 ADR 003: Sparse Graph-Colored FD and Optional JAX AD Backend

**Status**: Decided
**Context**: Default finite-difference Jacobians allocated dense `O(N^2)` matrices and required `O(N)` RHS evaluations, which does not scale to 2D/3D PDEs and offers no exact parameter or higher-order derivatives (`D^2 F`, `D^3 F`) needed for normal forms and codim-2 continuation. At the same time, adding a mandatory heavy AD dependency (JAX/PyTorch) would bloat lightweight installations.
**Decision**: Implement Curtis-Powell-Reid greedy distance-2 column coloring (`color_sparsity_pattern`, `sparse_fd_jacobian`) in `bice.core.derivatives` using only NumPy/SciPy, integrate optional `jacobian_sparsity` / `set_stencil_sparsity()` on `Equation` and `FiniteDifferencesEquation`, and provide an opt-in, lazily imported `JAXDerivativeBackend` via the `bice[jax]` extra.
**Consequences**: Sparse PDE Jacobians drop from `O(N)` to `O(bandwidth)` evaluations without extra required dependencies, while users opting into `bice[jax]` gain exact colored sparse Jacobians, matrix-free JVPs/VJPs, exact `dF/dp`, and exact higher-order directional derivatives.

## 9.4 ADR 004: Decoupled ContinuationProblem Protocol and First-Class Parameter Lenses

**Status**: Decided
**Context**: Previously, all continuation problems had to subclass `Problem` and `Equation`, and continuation parameters were specified as mutable `(obj, "attr_name")` reflection tuples. This tightly coupled the continuation engine to built-in discretizations, prevented external solvers (FEniCSx, Firedrake, Dedalus, JAX) from plugging in directly, and broke functional purity needed for AD and multi-parameter continuation.
**Decision**: Introduce a structural `ContinuationProblemProtocol`, a functional callback-based `ContinuationProblem` (including `ContinuationProblem.from_jax`), and explicit `ParameterSet` / `ParameterLens` abstractions (`ScalarParameterLens`, `MappingParameterLens`, `AttributeParameterLens`) in `bice.core.continuation_problem`. Keep `Problem` and `Equation` fully backward compatible while allowing `Problem.continuation_parameter` to accept a `ParameterLens` as well as legacy `(obj, attr)` tuples.
**Consequences**: External discretizations and AD backends can use bice's continuation, bordered linear solvers, and stability machinery directly without subclassing `Equation`, while pure `eval_rhs`/`eval_jacobian`/`eval_df_dp` methods enable clean multi-parameter and codim-2 continuation in Phase 2.
