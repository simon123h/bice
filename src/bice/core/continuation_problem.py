"""Decoupled ContinuationProblem protocol, functional API, and first-class parameter lenses."""

from __future__ import annotations

import copy
from collections.abc import Callable, Iterator, Mapping
from typing import TYPE_CHECKING, Any, Protocol, cast, runtime_checkable

import numpy as np
import scipy.sparse as sp

from bice.continuation.continuation_steppers import ContinuationStepper, PseudoArclengthContinuation

from .derivatives import (
    FD_EPS_CENTRAL,
    JAXDerivativeBackend,
    color_sparsity_pattern,
    dense_fd_jacobian,
    sparse_fd_jacobian,
)
from .problem import ProblemSettings
from .solution import BifurcationDiagram, Solution
from .solvers import AbstractNewtonSolver, EigenSolver, MyNewtonSolver
from .types import Array, ArrayLike, DataDict, Matrix

if TYPE_CHECKING:
    from .storage import CheckpointPolicy, EventEmitter, ObservableRecorder


class ParameterLens:
    """
    Composable accessor for reading and updating a scalar parameter inside a parameter container.

    Supports both pure non-mutating updates (:meth:`with_value`, suitable for
    automatic differentiation and functional evaluation) and in-place updates
    (:meth:`set`).
    """

    def __init__(self, name: str) -> None:
        """
        Initialize the ParameterLens.

        Parameters
        ----------
        name
            Human-readable name of the parameter (used in bifurcation diagrams).
        """
        self.name = name

    def get(self, params: Any) -> float:
        """Read the scalar parameter value from ``params``."""
        raise NotImplementedError

    def with_value(self, params: Any, value: float) -> Any:
        """Return a new parameter container with this parameter set to ``value``."""
        raise NotImplementedError

    def set(self, params: Any, value: float) -> Any:
        """
        Update this parameter to ``value`` and return the updated container.

        For immutable containers (e.g., scalars or frozen dataclasses), returns
        a new container; for mutable containers, updates in place and returns
        the container.
        """
        return self.with_value(params, value)


class ScalarParameterLens(ParameterLens):
    """Lens for a standalone scalar continuation parameter."""

    def __init__(self, name: str = "p") -> None:
        """Initialize the ScalarParameterLens."""
        super().__init__(name=name)

    def get(self, params: Any) -> float:
        """Return the scalar parameter as a float."""
        return float(params)

    def with_value(self, params: Any, value: float) -> float:
        """Return the new scalar value."""
        return float(value)


class MappingParameterLens(ParameterLens):
    """Lens targeting a named key inside a ``dict`` or :class:`ParameterSet`."""

    def __init__(self, key: str) -> None:
        """
        Initialize the MappingParameterLens.

        Parameters
        ----------
        key
            Parameter key inside the mapping.
        """
        super().__init__(name=key)
        self.key = key

    def get(self, params: Any) -> float:
        """Read ``params[key]`` as a float."""
        return float(params[self.key])

    def with_value(self, params: Any, value: float) -> Any:
        """Return a shallow copy of ``params`` with ``key`` set to ``value``."""
        if isinstance(params, ParameterSet):
            return params.with_updated(**{self.key: float(value)})
        updated = dict(params)
        updated[self.key] = float(value)
        return updated

    def set(self, params: Any, value: float) -> Any:
        """Mutate ``params[key] = float(value)`` in place and return ``params``."""
        params[self.key] = float(value)
        return params


class AttributeParameterLens(ParameterLens):
    """Lens targeting a named attribute on an object (bridges legacy ``(obj, attr)`` tuples)."""

    def __init__(self, attr: str, target: object | None = None) -> None:
        """
        Initialize the AttributeParameterLens.

        Parameters
        ----------
        attr
            Attribute name on the parameter object (or on ``target`` if bound).
        target
            Optional bound object (for compatibility with legacy ``Problem``).
        """
        super().__init__(name=attr)
        self.attr = attr
        self.target = target

    def get(self, params: Any = None) -> float:
        """Read the attribute value as a float."""
        obj = self.target if self.target is not None else params
        return float(getattr(obj, self.attr))

    def with_value(self, params: Any, value: float) -> Any:
        """Return a shallow copy of the parameter object with the attribute updated."""
        obj = self.target if self.target is not None else params
        cloned = copy.copy(obj)
        setattr(cloned, self.attr, float(value))
        return cloned

    def set(self, params: Any, value: float) -> Any:
        """Set the attribute in place and return the object."""
        obj = self.target if self.target is not None else params
        setattr(obj, self.attr, float(value))
        return obj


class ParameterSet(Mapping[str, float]):
    """
    First-class parameter container supporting dict-style, attribute-style, and pure functional access.

    Example
    -------
    >>> params = ParameterSet(r=-0.01, kc=0.5)
    >>> params["r"], params.kc
    (-0.01, 0.5)
    >>> params2 = params.with_updated(r=0.05)  # non-mutating copy
    """

    def __init__(self, initial: Mapping[str, float] | None = None, **kwargs: float) -> None:
        """
        Initialize a ParameterSet.

        Parameters
        ----------
        initial
            Optional mapping of parameter names to float values.
        **kwargs
            Additional parameter key-value pairs.
        """
        data: dict[str, float] = {}
        if initial is not None:
            for k, v in initial.items():
                data[str(k)] = float(v)
        for k, v in kwargs.items():
            data[str(k)] = float(v)
        object.__setattr__(self, "_data", data)

    def __getitem__(self, key: str) -> float:
        """Return parameter value by key."""
        data: dict[str, float] = object.__getattribute__(self, "_data")
        return data[key]

    def __setitem__(self, key: str, value: float) -> None:
        """Set parameter value by key."""
        data: dict[str, float] = object.__getattribute__(self, "_data")
        data[key] = float(value)

    def __iter__(self) -> Iterator[str]:
        """Iterate over parameter names."""
        data: dict[str, float] = object.__getattribute__(self, "_data")
        return iter(data)

    def __len__(self) -> int:
        """Return number of parameters."""
        data: dict[str, float] = object.__getattribute__(self, "_data")
        return len(data)

    def __getattr__(self, name: str) -> float:
        """Allow attribute-style read access ``params.r``."""
        data: dict[str, float] = object.__getattribute__(self, "_data")
        if name in data:
            return data[name]
        raise AttributeError(f"ParameterSet has no parameter '{name}'")

    def __setattr__(self, name: str, value: Any) -> None:
        """Allow attribute-style write access ``params.r = 0.1``."""
        data: dict[str, float] = object.__getattribute__(self, "_data")
        data[name] = float(value)

    def copy(self) -> ParameterSet:
        """Return a shallow copy of this ParameterSet."""
        data: dict[str, float] = object.__getattribute__(self, "_data")
        return ParameterSet(data)

    def with_updated(self, **updates: float) -> ParameterSet:
        """Return a new ParameterSet with the specified parameters updated."""
        cloned = self.copy()
        for k, v in updates.items():
            cloned[k] = float(v)
        return cloned

    def to_dict(self) -> dict[str, float]:
        """Convert to a plain ``dict[str, float]``."""
        data: dict[str, float] = object.__getattribute__(self, "_data")
        return dict(data)

    def lens(self, name: str) -> MappingParameterLens:
        """Create a :class:`MappingParameterLens` for parameter ``name``."""
        if name not in self:
            raise KeyError(f"Parameter '{name}' not found in ParameterSet.")
        return MappingParameterLens(name)

    def __repr__(self) -> str:
        """Return a readable string representation."""
        data: dict[str, float] = object.__getattribute__(self, "_data")
        items = ", ".join(f"{k}={v!r}" for k, v in data.items())
        return f"ParameterSet({items})"


class StateHistory:
    """
    Lightweight state and parameter history for :class:`ContinuationProblem`.

    Matches the interface of :class:`bice.core.problem.ProblemHistory` without
    requiring ``Equation`` instances.
    """

    def __init__(self, problem: ContinuationProblem) -> None:
        """Initialize StateHistory."""
        self.problem = problem
        self.max_length: int = 4
        self.type: str | None = None
        self._u: list[Array] = []
        self._t: list[float] = []
        self._dt: list[float] = []

    def update(self, history_type: str | None = None) -> None:
        """Record the current state, continuation parameter, and step size."""
        if self.type != history_type:
            self.clear()
            self.type = history_type
        self._u = [self.problem.u.copy()] + self._u[: self.max_length - 1]
        val = self.problem.get_continuation_parameter()
        dval = self.problem.continuation_stepper.ds
        self._t = [val] + self._t[: self.max_length - 1]
        self._dt = [dval] + self._dt[: self.max_length - 1]

    def u(self, t: int = 0) -> Array:
        """Return stored unknowns at backward index ``t``."""
        idx = abs(t)
        if idx >= self.length:
            raise IndexError(f"Unknowns u[t=-{idx}] requested, but history length is {self.length}")
        return self._u[idx]

    def time(self, t: int = 0) -> float:
        """Return stored parameter/time at backward index ``t``."""
        idx = abs(t)
        if idx >= self.length:
            raise IndexError(f"Parameter t=-{idx} requested, but history length is {self.length}")
        return self._t[idx]

    def continuation_parameter(self, t: int = 0) -> float:
        """Return stored continuation parameter at backward index ``t``."""
        return self.time(t)

    def step_size(self, t: int = 0) -> float:
        """Return stored step size at backward index ``t``."""
        idx = abs(t)
        if idx >= self.length:
            raise IndexError(f"Step size t=-{idx} requested, but history length is {self.length}")
        return self._dt[idx]

    @property
    def length(self) -> int:
        """Return the number of stored history points."""
        return len(self._t)

    def clear(self) -> None:
        """Clear all stored history."""
        self.type = None
        self._u = []
        self._t = []
        self._dt = []


@runtime_checkable
class ContinuationProblemProtocol(Protocol):
    """
    Structural protocol for any continuation-capable problem.

    Both the high-level OOP :class:`bice.core.problem.Problem` and the
    discretization-agnostic :class:`ContinuationProblem` satisfy this protocol,
    allowing steppers, solvers, and external backends to interoperate cleanly.
    """

    history: Any
    settings: ProblemSettings
    continuation_stepper: ContinuationStepper
    newton_solver: AbstractNewtonSolver
    eigen_solver: EigenSolver
    bifurcation_diagram: BifurcationDiagram

    @property
    def ndofs(self) -> int:
        """Number of degrees of freedom."""
        ...

    @property
    def u(self) -> Array:
        """Current flattened unknown vector."""
        ...

    @u.setter
    def u(self, u: ArrayLike) -> None:
        """Set the flattened unknown vector."""
        ...

    def rhs(self, u: Array) -> Array:
        """Evaluate residual F(u, p)."""
        ...

    def jacobian(self, u: ArrayLike) -> Matrix:
        """Evaluate Jacobian dF/du."""
        ...

    def mass_matrix(self) -> Matrix:
        """Return mass matrix M for M du/dt = F(u, p)."""
        ...

    @property
    def continuation_parameter_name(self) -> str | None:
        """Name of the active continuation parameter, or None if unset."""
        ...

    def get_continuation_parameter(self) -> float:
        """Return current value of the active continuation parameter."""
        ...

    def set_continuation_parameter(self, val: float | np.floating) -> None:
        """Set the active continuation parameter."""
        ...

    def newton_solve(self) -> None:
        """Solve F(u, p) = 0 for u."""
        ...

    def solve_eigenproblem(self) -> tuple[Array, Array]:
        """Compute eigenvalues and eigenvectors at the current state."""
        ...

    def continuation_step(self) -> None:
        """Perform a single continuation step."""
        ...

    def norm(self) -> float:
        """Return scalar solution measure for bifurcation diagrams."""
        ...

    def save(self, filename: str | None = None) -> DataDict:
        """Serialize the current state."""
        ...


def _resolve_lens(params: Any, param: str | ParameterLens | None) -> ParameterLens:
    """Resolve a parameter key, lens, or scalar into a concrete ParameterLens."""
    if isinstance(param, ParameterLens):
        return param
    if isinstance(param, str):
        if isinstance(params, (dict, ParameterSet, Mapping)):
            return MappingParameterLens(param)
        return AttributeParameterLens(param)
    # No explicit param name: treat params itself as a scalar float
    if np.ndim(params) == 0 and not isinstance(params, (dict, ParameterSet, Mapping)):
        return ScalarParameterLens("p")
    raise ValueError("Must specify 'param' (key name or ParameterLens) when 'params' is not a scalar.")


class ContinuationProblem:
    """
    Discretization-agnostic functional continuation problem.

    Wraps user-supplied callbacks ``F(u, p)`` (plus optional ``J``, ``M``,
    ``dFdp``, ``sparsity``, and custom ``norm``) directly into bice's
    continuation, Newton, and stability machinery—without requiring users to
    subclass :class:`bice.core.equation.Equation` or :class:`bice.core.problem.Problem`.

    Designed to make integrating external discretizations (FEniCSx, Firedrake,
    scikit-fem, Dedalus, JAX, custom C++/Cython solvers) straightforward.
    """

    def __init__(
        self,
        F: Callable[[Array, Any], Array],
        u0: ArrayLike,
        params: Any,
        param: str | ParameterLens | None = None,
        J: Callable[[Array, Any], Matrix] | None = None,
        M: Matrix | Callable[[Array, Any], Matrix] | None = None,
        dFdp: Callable[[Array, Any], Array] | None = None,
        sparsity: Matrix | None = None,
        norm: Callable[[Array, Any], float] | None = None,
    ) -> None:
        """
        Initialize a ContinuationProblem.

        Parameters
        ----------
        F
            Residual function ``F(u, params) -> Array``.
        u0
            Initial state vector.
        params
            Parameter container (scalar float, ``dict``, :class:`ParameterSet`,
            or custom object/dataclass).
        param
            Active continuation parameter selector (key/attribute name or
            :class:`ParameterLens`). Optional when ``params`` is a scalar float.
        J
            Optional Jacobian callback ``J(u, params) -> Matrix``. If omitted,
            automatically uses graph-colored sparse FD when ``sparsity`` is
            given, or scaled dense FD otherwise.
        M
            Optional mass matrix (constant ``Matrix`` or callback
            ``M(u, params) -> Matrix``). Defaults to the sparse identity matrix.
        dFdp
            Optional exact parameter derivative callback
            ``dFdp(u, params) -> Array`` with respect to the active parameter.
        sparsity
            Optional Jacobian sparsity pattern for ``O(num_colors)`` sparse FD.
        norm
            Optional custom norm/observable callback ``norm(u, params) -> float``.
        """
        self._F = F
        self._J = J
        self._M = M
        self._dFdp = dFdp
        self._norm_fn = norm
        self._u: Array = np.asarray(u0, dtype=np.float64).ravel().copy()
        self.params: Any = params.copy() if isinstance(params, (dict, ParameterSet)) else params
        self._lens: ParameterLens = _resolve_lens(self.params, param)

        self._sparsity: sp.csc_matrix | None = None
        self._colors: np.ndarray[Any, np.dtype[np.intp]] | None = None
        if sparsity is not None:
            S = sp.csc_matrix(sparsity)
            S.eliminate_zeros()
            self._sparsity = S
            self._colors = color_sparsity_pattern(S)

        #: Continuation stepper (defaults to PseudoArclengthContinuation)
        self.continuation_stepper: ContinuationStepper = PseudoArclengthContinuation()
        #: Newton solver (defaults to MyNewtonSolver with analytical/colored Jacobian)
        self.newton_solver: AbstractNewtonSolver = MyNewtonSolver()
        #: Eigensolver for stability analysis
        self.eigen_solver: EigenSolver = EigenSolver()
        #: Problem settings
        self.settings: ProblemSettings = ProblemSettings()
        #: Continuation history
        self.history: StateHistory = StateHistory(self)
        #: Bifurcation diagram storing branches and solutions
        self.bifurcation_diagram: BifurcationDiagram = BifurcationDiagram()
        #: Optional multi-observable recorder executed after each continuation step
        self.observable_recorder: ObservableRecorder | None = None
        #: Optional structured event bus for step / bifurcation / checkpoint hooks
        self.event_emitter: EventEmitter | None = None
        #: Optional policy controlling per-step state retention and disk checkpoints
        self.checkpoint_policy: CheckpointPolicy | None = None

    @classmethod
    def from_jax(
        cls,
        f: Callable[[Any, Any], Any],
        u0: ArrayLike,
        params: Any,
        param: str | ParameterLens | None = None,
        sparsity: Matrix | None = None,
        M: Matrix | Callable[[Array, Any], Matrix] | None = None,
        norm: Callable[[Array, Any], float] | None = None,
        jit: bool = True,
        jax_module: Any | None = None,
        jnp_module: Any | None = None,
    ) -> ContinuationProblem:
        """
        Construct a :class:`ContinuationProblem` backed by :class:`JAXDerivativeBackend`.

        Provides exact dense or graph-colored sparse Jacobians and exact
        parameter derivatives ``dF/dp`` automatically via JAX AD.

        Parameters
        ----------
        f
            Pure JAX-traceable function ``f(u, params) -> residual``.
        u0
            Initial state vector.
        params
            Scalar float, ``dict``, or :class:`ParameterSet`.
        param
            Active continuation parameter name or lens.
        sparsity
            Optional Jacobian sparsity pattern for colored sparse AD.
        M
            Optional mass matrix or callback.
        norm
            Optional custom norm callback.
        jit
            Whether to JIT-compile JAX callables.
        jax_module, jnp_module
            Optional injected JAX modules (for testing).

        Returns
        -------
        ContinuationProblem
            AD-enabled continuation problem instance.
        """
        # Convert ParameterSet to plain dict inside JAX calls for pytree compatibility
        is_param_set = isinstance(params, ParameterSet)
        lens = _resolve_lens(params, param)

        def _f_jax(u_in: Any, p_in: Any) -> Any:
            return f(u_in, p_in)

        backend = JAXDerivativeBackend(
            _f_jax,
            sparsity=sparsity,
            jit=jit,
            jax_module=jax_module,
            jnp_module=jnp_module,
        )

        def _unwrap(p_obj: Any) -> Any:
            return p_obj.to_dict() if isinstance(p_obj, ParameterSet) else p_obj

        def _rhs(u_in: Array, p_obj: Any) -> Array:
            return backend.rhs(u_in, _unwrap(p_obj))

        def _jac(u_in: Array, p_obj: Any) -> Matrix:
            return backend.jacobian(u_in, _unwrap(p_obj))

        def _df_dp(u_in: Array, p_obj: Any) -> Array:
            raw = backend.df_dp(u_in, _unwrap(p_obj))
            if isinstance(raw, dict):
                return np.asarray(raw[lens.name])
            return np.asarray(raw)

        prob = cls(
            F=_rhs,
            u0=u0,
            params=params.copy() if is_param_set else params,
            param=lens,
            J=_jac,
            M=M,
            dFdp=_df_dp,
            sparsity=sparsity,
            norm=norm,
        )
        # Keep backend accessible for higher-order AD (d2f, d3f, jvp, vjp)
        prob.ad_backend = backend  # type: ignore[attr-defined]
        return prob

    @property
    def ndofs(self) -> int:
        """Return number of degrees of freedom."""
        return int(self._u.size)

    @property
    def u(self) -> Array:
        """Return the flattened state vector."""
        return self._u

    @u.setter
    def u(self, val: ArrayLike) -> None:
        """Set the state vector."""
        arr = np.asarray(val)
        if arr.size != self._u.size:
            raise ValueError(f"Expected {self._u.size} unknowns, got {arr.size}.")
        self._u = arr.ravel().copy()

    @property
    def continuation_parameter(self) -> ParameterLens:
        """Return the active parameter lens (compatible with Solution)."""
        return self._lens

    @property
    def continuation_parameter_name(self) -> str:
        """Return the name of the active continuation parameter."""
        return self._lens.name

    def set_active_parameter(
        self,
        param: str | ParameterLens,
        dFdp: Callable[[Array, Any], Array] | None = None,
    ) -> None:
        """
        Switch the active continuation parameter without recreating the problem.

        Parameters
        ----------
        param
            New parameter key/attribute name or :class:`ParameterLens`.
        dFdp
            Optional exact derivative callback for the new parameter. If None,
            falls back to central finite differences unless backed by JAX dict AD.
        """
        self._lens = _resolve_lens(self.params, param)
        if dFdp is not None:
            self._dFdp = dFdp
        else:
            backend = getattr(self, "ad_backend", None)
            if isinstance(backend, JAXDerivativeBackend):
                active_name = self._lens.name

                def _df_dp_switched(u_in: Array, p_obj: Any) -> Array:
                    unwrapped = p_obj.to_dict() if isinstance(p_obj, ParameterSet) else p_obj
                    raw = backend.df_dp(u_in, unwrapped)
                    if isinstance(raw, dict):
                        return np.asarray(raw[active_name])
                    return np.asarray(raw)

                self._dFdp = _df_dp_switched
            else:
                self._dFdp = None

    def get_continuation_parameter(self) -> float:
        """Return the current value of the active continuation parameter."""
        return self._lens.get(self.params)

    def set_continuation_parameter(self, val: float | np.floating) -> None:
        """Set the active continuation parameter to ``val``."""
        self.params = self._lens.set(self.params, float(val))

    # --- Pure functional evaluation helpers (never mutate self.u or self.params) ---

    def eval_rhs(self, u: Array, params: Any | None = None) -> Array:
        """Evaluate ``F(u, params)`` without mutating problem state."""
        p = self.params if params is None else params
        return np.asarray(self._F(np.asarray(u).ravel(), p)).ravel()

    def eval_jacobian(self, u: ArrayLike, params: Any | None = None) -> Matrix:
        """Evaluate ``dF/du`` at ``(u, params)`` without mutating problem state."""
        u_vec = np.asarray(u).ravel()
        p = self.params if params is None else params
        if self._J is not None:
            return self._J(u_vec, p)

        def f_at_p(x: Array) -> Array:
            return np.asarray(self._F(x, p)).ravel()

        if self._sparsity is not None:
            return sparse_fd_jacobian(f_at_p, u_vec, self._sparsity, colors=self._colors)
        return dense_fd_jacobian(f_at_p, u_vec)

    def eval_df_dp(
        self,
        u: Array,
        param: str | ParameterLens | None = None,
        params: Any | None = None,
        eps: float = FD_EPS_CENTRAL,
    ) -> Array:
        """
        Evaluate ``dF/dp`` with respect to the active (or specified) parameter without mutating state.

        Parameters
        ----------
        u
            State vector.
        param
            Optional parameter name or lens (defaults to active parameter).
        params
            Optional parameter container (defaults to ``self.params``).
        eps
            Base central finite-difference step when no analytical/AD callback applies.

        Returns
        -------
        Array
            Parameter derivative vector of length ``ndofs``.
        """
        u_vec = np.asarray(u).ravel()
        p = self.params if params is None else params
        lens = self._lens if param is None else _resolve_lens(p, param)

        if lens.name == self._lens.name and self._dFdp is not None:
            return np.asarray(self._dFdp(u_vec, p)).ravel()

        p_val = lens.get(p)
        h = eps * max(1.0, abs(p_val))
        p_plus = lens.with_value(p, p_val + h)
        p_minus = lens.with_value(p, p_val - h)
        return cast(Array, (self.eval_rhs(u_vec, p_plus) - self.eval_rhs(u_vec, p_minus)) / (2.0 * h))

    # --- Protocol methods ---

    def rhs(self, u: Array) -> Array:
        """Calculate residual ``F(u, self.params)``."""
        return self.eval_rhs(u, self.params)

    def jacobian(self, u: ArrayLike) -> Matrix:
        """Calculate Jacobian ``dF/du`` at ``(u, self.params)``."""
        return self.eval_jacobian(u, self.params)

    def drhs_dp(self, u: Array) -> Array | None:
        """Return exact ``dF/dp`` when provided (or AD-backed), else None for stepper FD."""
        if self._dFdp is None:
            return None
        return np.asarray(self._dFdp(np.asarray(u).ravel(), self.params)).ravel()

    def mass_matrix(self) -> Matrix:
        """Return the mass matrix ``M``."""
        if self._M is None:
            return sp.eye(self.ndofs, format="csr")
        if callable(self._M):
            return self._M(self._u, self.params)
        return self._M

    def newton_solve(self) -> None:
        """Solve ``F(u, self.params) = 0`` for ``u`` and update ``self.u``."""
        self.u = self.newton_solver.solve(self.rhs, self.u, self.jacobian)

    def solve_eigenproblem(self) -> tuple[Array, Array]:
        """Compute eigenvalues and eigenvectors of ``J(u) v = lambda M v``."""
        return self.eigen_solver.solve(self.jacobian(self.u), self.mass_matrix(), k=self.settings.neigs)

    def continuation_step(self) -> None:
        """Perform one parameter continuation step and record it in ``self.bifurcation_diagram``."""
        self.history.update(history_type="continuation")
        self.continuation_stepper.step(self)

        param_name = self.continuation_parameter_name
        if self.bifurcation_diagram.parameter_name is None:
            self.bifurcation_diagram.parameter_name = param_name
        elif self.bifurcation_diagram.parameter_name != param_name:
            self.bifurcation_diagram = BifurcationDiagram()
            self.bifurcation_diagram.parameter_name = param_name

        branch = self.bifurcation_diagram.active_branch
        sol = Solution(self)
        branch.add_solution_point(sol)

        if self.settings.neigs is None or self.settings.neigs > 0:
            eigenvalues, _ = self.solve_eigenproblem()
            tol = self.settings.eigval_zero_tolerance
            sol.nunstable_eigenvalues = len([ev for ev in eigenvalues if np.real(ev) > tol])
            sol.nunstable_imaginary_eigenvalues = len([ev for ev in eigenvalues if np.real(ev) > tol and abs(np.imag(ev)) > tol])

        if self.observable_recorder is not None or self.checkpoint_policy is not None or self.event_emitter is not None:
            from .storage import apply_step_hooks

            apply_step_hooks(self, sol, branch)

    def new_branch(self) -> None:
        """Start a new branch in ``self.bifurcation_diagram`` and clear history."""
        self.bifurcation_diagram.new_branch()
        self.continuation_stepper.factory_reset()
        self.history.clear()

    def norm(self) -> float:
        """Return the scalar solution norm (defaults to Euclidean L2 norm)."""
        if self._norm_fn is not None:
            return float(self._norm_fn(self._u, self.params))
        return float(np.linalg.norm(self._u))

    def save(self, filename: str | None = None) -> DataDict:
        """Serialize the current state and active parameter value."""
        params_snapshot = self.params.to_dict() if isinstance(self.params, ParameterSet) else copy.copy(self.params)
        data: DataDict = {
            "u": self._u.copy(),
            "p": self.get_continuation_parameter(),
            "param_name": self.continuation_parameter_name,
            "params": params_snapshot,
        }
        if filename is not None:
            np.savez(filename, **data)
        return data

    def load(self, data: DataDict | Solution | str) -> None:
        """Restore state and parameter value from saved data."""
        if isinstance(data, Solution):
            data_dict: DataDict = data.data
        elif isinstance(data, str):
            data_dict = dict(np.load(data, allow_pickle=True))
        else:
            data_dict = data

        self.history.clear()
        self.u = data_dict["u"]
        if "p" in data_dict:
            self.set_continuation_parameter(float(data_dict["p"]))
