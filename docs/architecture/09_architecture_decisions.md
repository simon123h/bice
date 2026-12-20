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
