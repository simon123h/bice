# 5. Building Block View

## 5.1 Level 1: Package Architecture

`bice` is organized as a single Python package with strict, test-enforced import boundaries (`tests/unit/test_architecture.py` via `pytest-archon`). Core dependencies are limited to `numpy` and `scipy`; visualization, PDE discretizations, storage backends, sparse solvers, and AD are optional extras.

```mermaid
flowchart TD
    subgraph Core["bice Core (numpy + scipy only)"]
        CORE["bice.core\n(ContinuationProblem, solvers, derivatives, storage, Solution, legacy Problem)"]
        CONT["bice.continuation\n(codim1, codim2, normal_forms, collocation, shooting, cycle_bifurcations, constraints)"]
    end

    subgraph Optional["Optional / Built-in Subpackages"]
        PLOT["bice.plot\n(bice[plot]: matplotlib)"]
        PDE["bice.pde\n(bice[pde]: findiff, pseudospectral)"]
        TS["bice.time_steppers\n(lightweight ODE/DAE steppers)"]
        MEAS["bice.measure\n(Lyapunov exponents)"]
        DEMOS["bice.demos\n(headless benchmarks & interop demos)"]
    end

    CONT --> CORE
    PDE --> CORE
    TS --> CORE
    MEAS --> CORE
    DEMOS --> CORE
    DEMOS --> CONT
    CORE -.->|"deprecated .plot() shims"| PLOT
    CONT -.->|"deprecated .plot() shims"| PLOT
```

### 5.1.1 Package Responsibilities

- **`bice.core`**: Headless continuation primitives, `ContinuationProblem` / `ParameterLens`, Newton/bordered/Krylov/eigen solvers, sparse backend registry, graph-colored FD + `fornberg_weights` + optional `JAXDerivativeBackend`, observables, event hooks, and pickle-free HDF5/Zarr/NPZ+JSON storage.
- **`bice.continuation`**: Path continuation steppers (`NaturalContinuation`, `PseudoArclengthContinuation`), codim-1/codim-2 localization & tracking, normal forms & branch switching, Gauss-Legendre collocation, multiple shooting, harmonic balance, cycle bifurcations, deflation, and constraints (`VolumeConstraint`, `TranslationConstraint`, `FreezingConstraint`).
- **`bice.plot`**: Optional Matplotlib rendering helpers (`plot_equation`, `plot_diagram`, `plot_problem`, `plot_time_periodic_orbit`).
- **`bice.pde`**: Lightweight built-in finite-difference (`findiff`) and pseudospectral fallbacks (ADR 006).
- **`bice.time_steppers`**: Lightweight built-in ODE/DAE time-stepping fallbacks (`RungeKutta4`, `BDF`, `ImplicitEuler`, `CrankNicolson`).
- **`bice.measure`**: Dynamical diagnostics such as Lyapunov exponents.
- **`bice.demos`**: Runnable headless benchmark and interoperability examples.

## 5.2 Level 2: Legacy `Problem` Class Hierarchy

For compatibility with existing scripts and tutorials, `bice.core` still provides the object-oriented `Problem`/`Equation` API alongside the functional `ContinuationProblem` protocol:

```mermaid
classDiagram
    class Problem {
        +Equation eq
        +ContinuationStepper continuation_stepper
        +NewtonSolver newton_solver
        +EigenSolver eigen_solver
        +continuation_step()
        +newton_solve()
    }
    class Equation {
        +u: Array
        +rhs(u)
        +jacobian(u)
    }
    class ContinuationStepper {
        <<interface>>
        +step(problem)
    }
    class NewtonSolver {
        <<interface>>
        +solve(f, u0, jac)
    }
    class FiniteDifferencesEquation {
        +build_FD_matrices()
    }
    class PseudoArclengthContinuation {
        +step(problem)
    }

    Problem o-- Equation
    Problem o-- ContinuationStepper
    Problem o-- NewtonSolver
    Equation <|-- FiniteDifferencesEquation
    ContinuationStepper <|-- PseudoArclengthContinuation
```
