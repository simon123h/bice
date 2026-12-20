# Quickstart

`bice` offers two ways to define a continuation problem depending on your workflow:

1. **`ContinuationProblem`** — A lightweight, functional interface that wraps any residual callable `F(u, params)` without subclassing.
2. **`Problem` + `Equation`** — An object-oriented interface designed for multi-equation systems, PDEs, custom constraints, and time-stepping.

## Functional Interface (`ContinuationProblem`)

Use `ContinuationProblem` when you want to continue a standalone residual function $F(u, p) = 0$:

```python
import numpy as np
from bice import ContinuationProblem, ParameterSet


def pitchfork(u: np.ndarray, p: ParameterSet) -> np.ndarray:
    return p["r"] * u - u**3


prob = ContinuationProblem(
    F=pitchfork,
    u0=np.array([1.0]),
    params=ParameterSet(r=1.0),
    param="r",
)

# Refine the initial guess with Newton's method
prob.newton_solve()

# Perform continuation steps along parameter "r"
for _ in range(20):
    prob.continuation_step()
```

### Optional Performance Hooks

`ContinuationProblem` accepts optional callbacks to accelerate large systems:

- `J`: Analytical Jacobian `J(u, params) -> Matrix`.
- `sparsity`: Sparsity pattern matrix for $O(\text{num\_colors})$ graph-colored finite-difference Jacobians when `J` is omitted.
- `dFdp`: Exact parameter derivative `dFdp(u, params) -> Array`.
- `M`: Mass matrix (constant matrix or callback) for generalized eigenvalue problems and DAEs.

## Object-Oriented Interface (`Problem` + `Equation`)

For larger models or PDEs, subclass `Equation` (or `FiniteDifferencesEquation` / `PseudospectralEquation`) and register it on a `Problem`:

```python
import numpy as np
from bice import Equation, Problem


class PitchforkEquation(Equation):
    def __init__(self) -> None:
        super().__init__(shape=(1,))
        self.u = np.array([1.0])
        self.r = 1.0

    def rhs(self, u: np.ndarray) -> np.ndarray:
        return self.r * u - u**3


eq = PitchforkEquation()
problem = Problem()
problem.add_equation(eq)
problem.continuation_parameter = (eq, "r")

problem.newton_solve()
for _ in range(20):
    problem.continuation_step()
```

## Next Steps

- Browse the {doc}`../source/modules` for full API details on `bice.core`, `bice.continuation`, `bice.pde`, and `bice.time_steppers`.
- Check out the interactive notebooks and scripts under `src/bice/demos/` in the repository.
