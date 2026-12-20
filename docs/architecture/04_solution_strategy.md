# 4. Solution Strategy

The following architectural strategies guide _bice_:

- **Protocol-First, Decoupled Core**: Define minimal structural protocols (`ContinuationProblemProtocol`, `ParameterLens`, `BorderedLinearSolver`, and pluggable time-integrator/derivative interfaces) so the continuation engine never hard-depends on a specific discretization, ODE integrator, or AD framework.
- **Focused Core, Offloaded Supporting Concerns**: Concentrate development on continuation, stability, bifurcation analysis, and periodic-orbit solvers while delegating discretization and general-purpose time-stepping to specialized external libraries (keeping existing `bice.pde` and `bice.time_steppers` as lightweight convenience fallbacks).
- **Composable Problem Layers**: Provide both a lightweight functional `ContinuationProblem` (for external solvers and AD backends) and the higher-level OOP `Problem`/`Equation`/`EquationGroup` hierarchy on top of the same core steppers and solvers.
- **Sparse & Matrix-Free Readiness**: Use Keller's bordering algorithm, Curtis-Powell-Reid sparse graph-colored FD, and optional JAX AD (`JVP`/`VJP`/`D²F`/`D³F`) so algorithms scale cleanly from small ODEs to large 2D/3D PDEs.
- **Headless Core + Separate UI Boundary**: Keep visualization optional/decoupled and expose clean serialization and event hooks so a separate Vue 3 + TypeScript companion web UI can be built cleanly on top.
