"""Multi-observable recorders, structured event hooks, checkpointing, and disk-backed diagram storage."""

from __future__ import annotations

import importlib
import importlib.util
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from .solution import BifurcationDiagram, Branch, Solution
from .types import DataDict

if TYPE_CHECKING:
    from .continuation_problem import ContinuationProblemProtocol
    from .problem import Problem

    type ProblemLike = Problem | ContinuationProblemProtocol

type ObservableFn = Callable[[Any], float]
type EventHook = Callable[[ContinuationEvent], None]
type StorageFormat = Literal["auto", "hdf5", "zarr", "npz"]

SCHEMA_VERSION = "1.0"


def _module_available(name: str) -> bool:
    """Return True if an optional Python package can be imported."""
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


class ObservableRecorder:
    """
    Evaluate and record multiple named scalar observables along a continuation run.

    Replaces or supplements a single scalar ``norm()`` with an arbitrary mapping
    of named callables (e.g., ``{"l2_norm": ..., "max_u": ..., "energy": ...}``).
    """

    def __init__(self, observables: Mapping[str, ObservableFn] | None = None) -> None:
        self._observables: dict[str, ObservableFn] = dict(observables) if observables else {}

    def register(self, name: str, fn: ObservableFn) -> None:
        """Register or replace a named observable callable."""
        self._observables[name] = fn

    def names(self) -> list[str]:
        """Return registered observable names."""
        return list(self._observables.keys())

    def record(self, problem: ProblemLike) -> dict[str, float]:
        """Evaluate all registered observables on ``problem`` and return plain floats."""
        return {name: float(fn(problem)) for name, fn in self._observables.items()}


@dataclass(frozen=True)
class ContinuationEvent:
    """
    Structured, JSON-serializable event emitted during continuation.

    Designed for headless logging, HPC checkpoint triggers, and future
    streaming to a companion web UI over WebSockets.
    """

    kind: str
    step: int
    parameter: float
    norm: float
    branch_id: int | None = None
    observables: dict[str, float] = field(default_factory=dict)
    bifurcation_type: str | None = None
    message: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        """Serialize the event to a JSON-compatible dictionary."""
        return {
            "schema_version": self.schema_version,
            "kind": self.kind,
            "step": self.step,
            "parameter": self.parameter,
            "norm": self.norm,
            "branch_id": self.branch_id,
            "observables": dict(self.observables),
            "bifurcation_type": self.bifurcation_type,
            "message": self.message,
            "extra": dict(self.extra),
        }

    def to_json(self) -> str:
        """Serialize the event to a JSON string."""
        return json.dumps(self.to_dict())


class EventEmitter:
    """Lightweight pub/sub bus for :class:`ContinuationEvent` hooks."""

    def __init__(self) -> None:
        self._listeners: dict[str, list[EventHook]] = {}

    def on(self, kind: str, callback: EventHook) -> None:
        """Subscribe ``callback`` to events of ``kind`` (use ``"*"`` for all events)."""
        self._listeners.setdefault(kind, []).append(callback)

    def off(self, kind: str, callback: EventHook) -> None:
        """Unsubscribe ``callback`` from events of ``kind``."""
        if kind in self._listeners:
            self._listeners[kind] = [cb for cb in self._listeners[kind] if cb is not callback]

    def emit(self, event: ContinuationEvent) -> None:
        """Dispatch ``event`` to matching and wildcard listeners."""
        for cb in list(self._listeners.get(event.kind, ())):
            cb(event)
        if event.kind != "*":
            for cb in list(self._listeners.get("*", ())):
                cb(event)


@dataclass
class CheckpointPolicy:
    """
    Controls selective state retention and disk checkpointing during continuation.

    Attributes
    ----------
    every_n_steps
        Persist/retain full state every ``every_n_steps`` continuation steps.
        Set to ``0`` to disable periodic full-state snapshots.
    keep_bifurcations
        Always retain full state snapshots at detected bifurcation points.
    checkpoint_dir
        Optional directory where incremental ``diagram`` checkpoints are written.
    format
        Storage format passed to :func:`save_diagram`.
    """

    every_n_steps: int = 1
    keep_bifurcations: bool = True
    checkpoint_dir: str | Path | None = None
    format: StorageFormat = "auto"

    def should_save_state(self, step: int, is_bifurcation: bool = False) -> bool:
        """Return True if a full state vector should be stored at this step."""
        if self.keep_bifurcations and is_bifurcation:
            return True
        if self.every_n_steps <= 0:
            return False
        return step % self.every_n_steps == 0


def _resolve_storage_format(path: Path, fmt: StorageFormat) -> Literal["hdf5", "zarr", "npz"]:
    """Determine storage format from explicit flag, file suffix, and installed packages."""
    if fmt != "auto":
        return fmt
    suffix = path.suffix.lower()
    if suffix in (".h5", ".hdf5"):
        if _module_available("h5py"):
            return "hdf5"
        raise ImportError(
            "Saving/loading HDF5 files requires 'h5py'. Install it with `pip install h5py` or use format='npz' / a .npz path."
        )
    if suffix == ".zarr":
        if _module_available("zarr"):
            return "zarr"
        raise ImportError(
            "Saving/loading Zarr stores requires 'zarr'. Install it with `pip install zarr` or use format='npz' / a .npz path."
        )
    if suffix == ".npz":
        return "npz"
    if _module_available("h5py"):
        return "hdf5"
    if _module_available("zarr"):
        return "zarr"
    return "npz"


def _serialize_branch_arrays(branch: Branch, include_states: bool) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Convert a Branch into JSON-safe metadata and numeric NumPy arrays."""
    sols = branch.solutions
    n = len(sols)
    p = np.array([float(s.p) for s in sols], dtype=np.float64)
    norm = np.array([float(s.norm) for s in sols], dtype=np.float64)
    n_unst = np.array([-1 if s.nunstable_eigenvalues is None else int(s.nunstable_eigenvalues) for s in sols], dtype=np.int64)
    n_unst_im = np.array(
        [-1 if s.nunstable_imaginary_eigenvalues is None else int(s.nunstable_imaginary_eigenvalues) for s in sols],
        dtype=np.int64,
    )
    tangent_p = np.array([np.nan if s.tangent_p is None else float(s.tangent_p) for s in sols], dtype=np.float64)

    obs_keys: list[str] = sorted({k for s in sols for k in s.observables.keys()})
    arrays: dict[str, np.ndarray] = {
        "p": p,
        "norm": norm,
        "nunstable_eigenvalues": n_unst,
        "nunstable_imaginary_eigenvalues": n_unst_im,
        "tangent_p": tangent_p,
    }
    for key in obs_keys:
        arrays[f"obs__{key}"] = np.array([float(s.observables.get(key, np.nan)) for s in sols], dtype=np.float64)

    state_keys: list[str] = []
    if include_states and n > 0:
        # Collect numeric array keys present uniformly across all solutions
        common_keys = set(sols[0].data.keys()) if isinstance(sols[0].data, dict) else set()
        for s in sols[1:]:
            if isinstance(s.data, dict):
                common_keys &= set(s.data.keys())
            else:
                common_keys = set()
                break
        for key in sorted(common_keys):
            vals = [s.data[key] for s in sols]
            if all(isinstance(v, np.ndarray) and v.dtype != object for v in vals):
                shapes = {v.shape for v in vals}
                if len(shapes) == 1:
                    arrays[f"state__{key}"] = np.stack(vals, axis=0)
                    state_keys.append(key)

    meta: dict[str, Any] = {
        "id": int(branch.id),
        "n_solutions": n,
        "solution_ids": [int(s.id) for s in sols],
        "bifurcation_types": [s._bifurcation_type if s._bifurcation_type is not None else "" for s in sols],
        "observable_keys": obs_keys,
        "state_keys": state_keys,
    }
    return meta, arrays


def _deserialize_branch(meta: dict[str, Any], arrays: Mapping[str, np.ndarray]) -> Branch:
    """Reconstruct a Branch from JSON metadata and numeric NumPy arrays."""
    branch = Branch()
    branch.id = int(meta["id"])
    n = int(meta["n_solutions"])
    p = np.asarray(arrays["p"], dtype=np.float64)
    norm = np.asarray(arrays["norm"], dtype=np.float64)
    n_unst = np.asarray(arrays["nunstable_eigenvalues"], dtype=np.int64)
    n_unst_im = np.asarray(arrays["nunstable_imaginary_eigenvalues"], dtype=np.int64)
    tangent_p = np.asarray(arrays["tangent_p"], dtype=np.float64) if "tangent_p" in arrays else np.full(n, np.nan)
    obs_keys: list[str] = list(meta.get("observable_keys", []))
    state_keys: list[str] = list(meta.get("state_keys", []))
    bif_types: list[str] = list(meta.get("bifurcation_types", [""] * n))
    sol_ids: list[int] = list(meta.get("solution_ids", list(range(1, n + 1))))

    for i in range(n):
        sol = Solution()
        sol.id = int(sol_ids[i])
        sol.p = float(p[i])
        sol.norm = float(norm[i])
        sol.nunstable_eigenvalues = None if int(n_unst[i]) < 0 else int(n_unst[i])
        sol.nunstable_imaginary_eigenvalues = None if int(n_unst_im[i]) < 0 else int(n_unst_im[i])
        sol.tangent_p = None if not np.isfinite(tangent_p[i]) else float(tangent_p[i])
        if bif_types[i]:
            sol._bifurcation_type = bif_types[i]
        sol.observables = {
            k: float(arrays[f"obs__{k}"][i]) for k in obs_keys if f"obs__{k}" in arrays and np.isfinite(arrays[f"obs__{k}"][i])
        }
        data: DataDict = {}
        for k in state_keys:
            arr_key = f"state__{k}"
            if arr_key in arrays:
                data[k] = np.asarray(arrays[arr_key][i]).copy()
        sol.data = data
        branch.add_solution_point(sol)
    return branch


def _diagram_metadata(diagram: BifurcationDiagram, branch_metas: list[dict[str, Any]]) -> dict[str, Any]:
    """Build top-level JSON metadata for a BifurcationDiagram."""
    return {
        "schema_version": SCHEMA_VERSION,
        "parameter_name": diagram.parameter_name,
        "norm_name": diagram.norm_name,
        "xlim": list(diagram.xlim) if diagram.xlim is not None else None,
        "ylim": list(diagram.ylim) if diagram.ylim is not None else None,
        "active_branch_id": int(diagram.active_branch.id) if diagram.active_branch is not None else None,
        "branches": branch_metas,
    }


def _apply_diagram_metadata(meta: dict[str, Any], branches: list[Branch]) -> BifurcationDiagram:
    """Reconstruct a BifurcationDiagram from metadata and loaded branches."""
    diagram = BifurcationDiagram()
    diagram.branches = []
    diagram.parameter_name = meta.get("parameter_name")
    diagram.norm_name = str(meta.get("norm_name", "norm"))
    xlim = meta.get("xlim")
    ylim = meta.get("ylim")
    diagram.xlim = (float(xlim[0]), float(xlim[1])) if xlim is not None else None
    diagram.ylim = (float(ylim[0]), float(ylim[1])) if ylim is not None else None
    for b in branches:
        diagram.branches.append(b)
    active_id = meta.get("active_branch_id")
    active = diagram.get_branch_by_ID(int(active_id)) if active_id is not None else None
    if active is not None:
        diagram.active_branch = active
    elif diagram.branches:
        diagram.active_branch = diagram.branches[-1]
    else:
        diagram.active_branch = diagram.new_branch()
    return diagram


def save_diagram(
    diagram: BifurcationDiagram,
    path: str | Path,
    format: StorageFormat = "auto",
    include_states: bool = True,
) -> Path:
    """
    Save a :class:`BifurcationDiagram` to disk in HDF5, Zarr, or NPZ+JSON format.

    All formats store structured JSON metadata (schema version, parameter/norm
    names, branch IDs, observable keys, bifurcation annotations) alongside
    dense numeric arrays—no Python pickle required.
    """
    target = Path(path)
    resolved = _resolve_storage_format(target, format)
    branch_metas: list[dict[str, Any]] = []
    branch_arrays: list[dict[str, np.ndarray]] = []
    for branch in diagram.branches:
        m, a = _serialize_branch_arrays(branch, include_states=include_states)
        branch_metas.append(m)
        branch_arrays.append(a)
    meta = _diagram_metadata(diagram, branch_metas)
    meta_json = json.dumps(meta)

    target.parent.mkdir(parents=True, exist_ok=True)
    if resolved == "npz":
        payload: dict[str, Any] = {"__metadata__": np.array(meta_json)}
        for idx, arrays in enumerate(branch_arrays):
            for k, arr in arrays.items():
                payload[f"b{idx}__{k}"] = arr
        np.savez(str(target), **payload)
        return target if target.suffix == ".npz" else target.with_suffix(".npz")

    if resolved == "hdf5":
        h5py = importlib.import_module("h5py")
        with h5py.File(str(target), "w") as f:
            f.attrs["metadata"] = meta_json
            branches_grp = f.create_group("branches")
            for idx, arrays in enumerate(branch_arrays):
                grp = branches_grp.create_group(f"b{idx}")
                for k, arr in arrays.items():
                    grp.create_dataset(k, data=arr)
        return target

    # resolved == "zarr"
    zarr = importlib.import_module("zarr")
    root = zarr.open_group(str(target), mode="w")
    root.attrs["metadata"] = meta_json
    branches_grp = root.create_group("branches")
    for idx, arrays in enumerate(branch_arrays):
        grp = branches_grp.create_group(f"b{idx}")
        for k, arr in arrays.items():
            # Zarr v3 uses create_array; Zarr v2 uses create_dataset
            if hasattr(grp, "create_array"):
                grp.create_array(k, data=arr)
            else:
                grp.create_dataset(k, data=arr)
    return target


def load_diagram(path: str | Path, format: StorageFormat = "auto") -> BifurcationDiagram:
    """Load a :class:`BifurcationDiagram` previously saved with :func:`save_diagram`."""
    target = Path(path)
    resolved = _resolve_storage_format(target, format)

    if resolved == "npz":
        with np.load(str(target), allow_pickle=False) as archive:
            meta = json.loads(str(archive["__metadata__"].item()))
            branches: list[Branch] = []
            for idx, b_meta in enumerate(meta["branches"]):
                prefix = f"b{idx}__"
                b_arrays = {k[len(prefix) :]: archive[k] for k in archive.files if k.startswith(prefix)}
                branches.append(_deserialize_branch(b_meta, b_arrays))
        return _apply_diagram_metadata(meta, branches)

    if resolved == "hdf5":
        h5py = importlib.import_module("h5py")
        with h5py.File(str(target), "r") as f:
            meta = json.loads(str(f.attrs["metadata"]))
            branches = []
            for idx, b_meta in enumerate(meta["branches"]):
                grp = f["branches"][f"b{idx}"]
                b_arrays = {k: np.asarray(grp[k]) for k in grp.keys()}
                branches.append(_deserialize_branch(b_meta, b_arrays))
        return _apply_diagram_metadata(meta, branches)

    # resolved == "zarr"
    zarr = importlib.import_module("zarr")
    root = zarr.open_group(str(target), mode="r")
    meta = json.loads(str(root.attrs["metadata"]))
    branches = []
    for idx, b_meta in enumerate(meta["branches"]):
        grp = root["branches"][f"b{idx}"]
        b_arrays = {k: np.asarray(grp[k]) for k in grp.keys()}
        branches.append(_deserialize_branch(b_meta, b_arrays))
    return _apply_diagram_metadata(meta, branches)


def apply_step_hooks(problem: Any, sol: Solution, branch: Branch) -> None:
    """
    Execute optional ``observable_recorder``, ``checkpoint_policy``, and ``event_emitter`` hooks.

    Shared by :meth:`Problem.continuation_step` and
    :meth:`ContinuationProblem.continuation_step`. Zero-overhead no-op when all
    three attributes are ``None``.
    """
    recorder: ObservableRecorder | None = getattr(problem, "observable_recorder", None)
    policy: CheckpointPolicy | None = getattr(problem, "checkpoint_policy", None)
    emitter: EventEmitter | None = getattr(problem, "event_emitter", None)
    if recorder is None and policy is None and emitter is None:
        return

    step_idx = len(branch.solutions) - 1
    if recorder is not None:
        sol.observables = recorder.record(problem)

    is_bif = sol.is_bifurcation()
    bif_type = sol.bifurcation_type() or None

    if policy is not None:
        keep = policy.should_save_state(step_idx, is_bifurcation=is_bif)
        if not keep:
            sol.data = {}
        elif policy.checkpoint_dir is not None:
            ext = {"hdf5": ".h5", "zarr": ".zarr", "npz": ".npz"}.get(policy.format, ".npz")
            ckpt_path = Path(policy.checkpoint_dir) / f"checkpoint_b{branch.id}_s{step_idx}{ext}"
            saved = save_diagram(problem.bifurcation_diagram, ckpt_path, format=policy.format, include_states=True)
            if emitter is not None:
                emitter.emit(
                    ContinuationEvent(
                        kind="checkpoint",
                        step=step_idx,
                        parameter=sol.p,
                        norm=sol.norm,
                        branch_id=branch.id,
                        observables=sol.observables,
                        bifurcation_type=bif_type,
                        extra={"path": str(saved)},
                    )
                )

    if emitter is not None:
        emitter.emit(
            ContinuationEvent(
                kind="step",
                step=step_idx,
                parameter=sol.p,
                norm=sol.norm,
                branch_id=branch.id,
                observables=sol.observables,
                bifurcation_type=bif_type,
            )
        )
        if is_bif:
            emitter.emit(
                ContinuationEvent(
                    kind="bifurcation",
                    step=step_idx,
                    parameter=sol.p,
                    norm=sol.norm,
                    branch_id=branch.id,
                    observables=sol.observables,
                    bifurcation_type=bif_type,
                )
            )


def diagram_to_summary_dict(diagram: BifurcationDiagram) -> dict[str, Any]:
    """
    Convert a :class:`BifurcationDiagram` into a JSON-serializable summary dict.

    Omits heavy state arrays so downstream APIs (such as a companion web UI)
    can quickly render bifurcation curves, stability styling, observables, and
    bifurcation markers.
    """
    branches_out: list[dict[str, Any]] = []
    for branch in diagram.branches:
        sols = branch.solutions
        obs_keys = sorted({k for s in sols for k in s.observables.keys()})
        state_keys = sorted(
            {k for s in sols if isinstance(s.data, dict) for k, v in s.data.items() if isinstance(v, np.ndarray) and v.dtype != object}
        )
        observables: dict[str, list[float | None]] = {
            k: [float(s.observables[k]) if k in s.observables and np.isfinite(s.observables[k]) else None for s in sols] for k in obs_keys
        }
        branches_out.append(
            {
                "id": int(branch.id),
                "n_solutions": len(sols),
                "solution_ids": [int(s.id) for s in sols],
                "p": [float(s.p) for s in sols],
                "norm": [float(s.norm) for s in sols],
                "nunstable_eigenvalues": [s.nunstable_eigenvalues for s in sols],
                "nunstable_imaginary_eigenvalues": [s.nunstable_imaginary_eigenvalues for s in sols],
                "bifurcation_types": [s.bifurcation_type() for s in sols],
                "observable_keys": obs_keys,
                "observables": observables,
                "state_keys": state_keys,
            }
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "parameter_name": diagram.parameter_name,
        "norm_name": diagram.norm_name,
        "xlim": list(diagram.xlim) if diagram.xlim is not None else None,
        "ylim": list(diagram.ylim) if diagram.ylim is not None else None,
        "active_branch_id": int(diagram.active_branch.id) if diagram.active_branch is not None else None,
        "branches": branches_out,
    }


def solution_state_to_dict(sol: Solution) -> dict[str, Any]:
    """
    Convert a single :class:`Solution` (including numeric state arrays) to a JSON-serializable dict.

    Complex arrays are encoded as ``{"real": ..., "imag": ..., "shape": ...}``
    so they roundtrip cleanly without NumPy-specific encoders.
    """
    state: dict[str, Any] = {}
    if isinstance(sol.data, dict):
        for k, v in sol.data.items():
            if isinstance(v, np.ndarray) and v.dtype != object:
                if np.iscomplexobj(v):
                    state[k] = {
                        "dtype": "complex",
                        "shape": list(v.shape),
                        "real": v.real.tolist(),
                        "imag": v.imag.tolist(),
                    }
                else:
                    state[k] = {
                        "dtype": "real",
                        "shape": list(v.shape),
                        "values": v.tolist(),
                    }
    return {
        "schema_version": SCHEMA_VERSION,
        "id": int(sol.id),
        "branch_id": int(sol.branch.id) if sol.branch is not None else None,
        "p": float(sol.p),
        "norm": float(sol.norm),
        "nunstable_eigenvalues": sol.nunstable_eigenvalues,
        "nunstable_imaginary_eigenvalues": sol.nunstable_imaginary_eigenvalues,
        "tangent_p": sol.tangent_p,
        "bifurcation_type": sol.bifurcation_type(),
        "observables": {k: float(v) for k, v in sol.observables.items()},
        "state": state,
    }
