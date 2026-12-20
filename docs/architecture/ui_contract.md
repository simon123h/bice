# UI & Server Contract (`v1.0`)

This document specifies the **zero-dependency, schema-versioned interface contract** between `bice` core and any external visualization or companion web UI repository (such as a future Vue 3 + TypeScript `bice-ui`).

All structures described here are implemented in `bice.core.storage` using plain JSON metadata and NumPy arrays (`SCHEMA_VERSION = "1.0"`).

```mermaid
sequenceDiagram
    participant UI as Companion Web UI
    participant SRV as Local Server (external repo)
    participant CORE as bice Core

    UI->>SRV: Load diagram (.npz / .h5 / .zarr)
    SRV->>CORE: load_diagram(path) -> diagram_to_summary_dict()
    SRV-->>UI: DiagramSummary JSON (branches, p, norm, observables, bif markers)

    UI->>SRV: Fetch solution profile
    SRV->>CORE: solution_state_to_dict(solution)
    SRV-->>UI: SolutionState JSON (real / complex numeric arrays)

    UI->>SRV: Command JSON (start / pause / reverse / switch_branch)
    SRV->>CORE: continuation_step() / switch_branch()
    CORE-->>SRV: ContinuationEvent.to_json()
    SRV-->>UI: WebSocket event stream
```

## 1. Persisted Diagram Artifacts (`save_diagram` / `load_diagram`)

Supported formats:
- **`.npz`** (zero extra dependencies; embedded JSON `__metadata__`, `allow_pickle=False`)
- **`.h5` / `.hdf5`** (`bice[storage]`: `h5py`; root attribute `metadata`, groups `/branches/b<idx>/`)
- **`.zarr`** (`bice[storage]`: `zarr`; root attribute `metadata`, groups `/branches/b<idx>/`)

Top-level JSON metadata:

```json
{
  "schema_version": "1.0",
  "parameter_name": "mu",
  "norm_name": "L2",
  "xlim": [-1.0, 5.0],
  "ylim": null,
  "active_branch_id": 1,
  "branches": [
    {
      "id": 1,
      "n_solutions": 3,
      "solution_ids": [1, 2, 3],
      "bifurcation_types": ["", "BP", ""],
      "observable_keys": ["energy", "max_u"],
      "state_keys": ["u"]
    }
  ]
}
```

Per-branch numeric arrays:
- `p` (`float64[n]`): continuation parameter values
- `norm` (`float64[n]`): primary scalar norm values
- `nunstable_eigenvalues` (`int64[n]`): count of unstable eigenvalues (`-1` means unknown/`None`)
- `nunstable_imaginary_eigenvalues` (`int64[n]`): count of unstable complex eigenvalues (`-1` means unknown/`None`)
- `tangent_p` (`float64[n]`): parameter component of continuation tangent (`NaN` means unknown/`None`)
- `obs__<name>` (`float64[n]`): recorded observable values from `ObservableRecorder`
- `state__<key>` (`numeric[n, ...]`): optional stacked solution state arrays (omitted when `include_states=False` or dropped by `CheckpointPolicy`)

## 2. REST Summary Helpers

- `diagram_to_summary_dict(diagram)` returns a lightweight JSON-serializable object containing all branches, parameters, norms, stability counts, bifurcation annotations, observable series, and available `state_keys` (no heavy field arrays).
- `solution_state_to_dict(solution)` returns a single solution's metadata plus numeric state arrays. Complex arrays are encoded as:

```json
{
  "dtype": "complex",
  "shape": [16],
  "real": [1.0, ...],
  "imag": [0.0, ...]
}
```

Real arrays are encoded as `{"dtype": "real", "shape": [...], "values": [...]}`.

## 3. Event Stream (`ContinuationEvent`)

When attached to `Problem` or `ContinuationProblem`, `continuation_step()` automatically invokes `observable_recorder`, `checkpoint_policy`, and `event_emitter`, emitting JSON-serializable `ContinuationEvent` objects:

```json
{
  "schema_version": "1.0",
  "kind": "step",
  "step": 12,
  "parameter": 1.25,
  "norm": 0.87,
  "branch_id": 1,
  "observables": {"energy": 0.42},
  "bifurcation_type": null,
  "message": null,
  "extra": {}
}
```

Event kinds:
- `"step"`: emitted after each continuation step.
- `"bifurcation"`: emitted in addition to `"step"` when `sol.is_bifurcation()` is true (`bifurcation_type` holds `"LP"`, `"BP"`, `"HP"`, etc.).
- `"checkpoint"`: emitted when `CheckpointPolicy` writes a diagram snapshot (`extra.path` holds the file path).
- Reserved for future server layers: `"branch_start"`, `"run_state"`, `"error"`.

## 4. Reserved Control Command Envelope (Future Live Server)

For an external local server driving `bice` over WebSocket, recommended command shapes are:

```json
{"cmd": "start"}
{"cmd": "pause"}
{"cmd": "reverse"}
{"cmd": "step"}
{"cmd": "stop"}
{"cmd": "set_settings", "ds": 0.05, "max_steps": 100, "tol": 1e-8}
{"cmd": "switch_branch", "branch_id": 1, "solution_id": 12, "amplitude": 0.1}
{"cmd": "save", "path": "run.npz", "format": "npz"}
```
