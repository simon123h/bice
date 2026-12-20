"""Unit tests for Phase 4 scale, freezing symmetries, observables, events, and persistence."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from bice import (
    BifurcationDiagram,
    CheckpointPolicy,
    ContinuationEvent,
    DirectBorderedLinearSolver,
    EigenSolver,
    Equation,
    EquationGroup,
    EventEmitter,
    KrylovBorderedLinearSolver,
    KrylovLinearSolver,
    MyNewtonSolver,
    ObservableRecorder,
    Solution,
    available_sparse_backends,
    load_diagram,
    register_sparse_backend,
    save_diagram,
    solve_sparse,
)
from bice.continuation import FreezingConstraint, so2_rotation_generator
from bice.core.types import Array


def _tridiag_spd(n: int) -> sp.csr_matrix:
    """Build a well-conditioned symmetric positive-definite tridiagonal matrix."""
    main = 4.0 * np.ones(n)
    off = -1.0 * np.ones(n - 1)
    return sp.diags([off, main, off], offsets=[-1, 0, 1], format="csr")


@pytest.mark.parametrize("method", ["gmres", "lgmres", "bicgstab"])
def test_krylov_linear_solver_matrix_free_and_preconditioned(method: str) -> None:
    """KrylovLinearSolver solves sparse, LinearOperator, and callable operators with preconditioner."""
    n = 25
    A = _tridiag_spd(n)
    b = np.linspace(1.0, 2.0, n)
    expected = spla.spsolve(A, b)
    inv_diag = 1.0 / A.diagonal()
    M = spla.LinearOperator(shape=(n, n), matvec=lambda v: inv_diag * v, dtype=np.float64)

    solver = KrylovLinearSolver(method=method, rtol=1e-10, preconditioner=M)  # type: ignore[arg-type]
    sol_sparse = solver.solve(A, b)
    np.testing.assert_allclose(sol_sparse, expected, rtol=1e-8, atol=1e-10)

    A_op = spla.LinearOperator(shape=(n, n), matvec=lambda v: A.dot(v), dtype=np.float64)
    sol_op = solver.solve(A_op, b)
    np.testing.assert_allclose(sol_op, expected, rtol=1e-8, atol=1e-10)

    sol_fn = solver(lambda v: np.asarray(A.dot(v)), b)
    np.testing.assert_allclose(sol_fn, expected, rtol=1e-8, atol=1e-10)


def test_krylov_bordered_solver_matches_direct() -> None:
    """KrylovBorderedLinearSolver matches DirectBorderedLinearSolver using LinearOperator J."""
    n = 20
    J = _tridiag_spd(n)
    rng = np.random.default_rng(42)
    b = rng.standard_normal(n)
    c = rng.standard_normal(n)
    d = 2.5
    f = rng.standard_normal(n)
    g = -1.3

    direct = DirectBorderedLinearSolver()
    x_ref, y_ref = direct.solve(J, b, c, d, f, g)

    J_op = spla.LinearOperator(shape=(n, n), matvec=lambda v: J.dot(v), dtype=np.float64)
    inv_diag = 1.0 / J.diagonal()
    M = spla.LinearOperator(shape=(n, n), matvec=lambda v: inv_diag * v, dtype=np.float64)

    krylov = KrylovBorderedLinearSolver(method="gmres", rtol=1e-10, preconditioner=M)
    x_k, y_k = krylov.solve(J_op, b, c, d, f, g)
    np.testing.assert_allclose(x_k, x_ref, rtol=1e-7, atol=1e-9)
    assert y_k == pytest.approx(y_ref, rel=1e-7, abs=1e-9)


def test_newton_solver_with_krylov_linear_solver() -> None:
    """MyNewtonSolver accepts KrylovLinearSolver for matrix-free Newton-Krylov steps."""
    n = 10
    A = _tridiag_spd(n)
    target = np.ones(n)

    def f(u: Array) -> Array:
        return np.asarray(A.dot(u) + 0.1 * u**3 - target, dtype=np.float64)

    def jac(u: Array) -> sp.csr_matrix:
        return (A + sp.diags(0.3 * u**2)).tocsr()

    newton = MyNewtonSolver(linear_solver=KrylovLinearSolver(method="gmres", rtol=1e-10))
    newton.convergence_tolerance = 1e-9
    sol = newton.solve(f, np.zeros(n), jac=jac)
    assert np.max(np.abs(f(sol))) < 1e-9


def test_eigensolver_accepts_linear_operator() -> None:
    """EigenSolver computes rightmost eigenvalues from a matrix-free LinearOperator."""
    diag = np.array([-5.0, -3.0, -1.5, -0.5, 0.2, 1.4, -2.0, -4.0, -6.0, -8.0])
    A_op = spla.LinearOperator(shape=(diag.size, diag.size), matvec=lambda v: diag * v, dtype=np.float64)
    es = EigenSolver()
    evals, _ = es.solve(A_op, k=2)
    np.testing.assert_allclose(np.sort(evals.real)[::-1], np.array([1.4, 0.2]), atol=1e-6)


def test_sparse_backend_registry_and_fallback() -> None:
    """Custom sparse backends can be registered and unknown backends raise ValueError."""
    assert "scipy" in available_sparse_backends()
    calls: list[int] = []

    def custom_backend(A: sp.spmatrix, b: Array) -> Array:
        calls.append(1)
        return np.asarray(spla.spsolve(A.tocsc(), b))

    register_sparse_backend("test_custom_phase4", custom_backend)
    assert "test_custom_phase4" in available_sparse_backends()

    A = _tridiag_spd(6)
    b = np.arange(6, dtype=np.float64)
    x = solve_sparse(A, b, backend="test_custom_phase4")
    assert len(calls) == 1
    np.testing.assert_allclose(A.dot(x), b, atol=1e-12)

    x_auto = solve_sparse(A, b, backend="auto")
    np.testing.assert_allclose(A.dot(x_auto), b, atol=1e-12)

    with pytest.raises(ValueError, match="Unknown sparse backend"):
        solve_sparse(A, b, backend="nonexistent_backend")


def test_freezing_constraint_so2_jacobian_and_residual() -> None:
    """FreezingConstraint enforces SO(2) phase condition with exact analytical Jacobian."""
    nx, ny = 8, 8
    xs = np.linspace(-1.0, 1.0, nx)
    ys = np.linspace(-1.0, 1.0, ny)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    d1_x = sp.diags([-0.5, 0.5], offsets=[-1, 1], shape=(nx, nx), format="csr") / (xs[1] - xs[0])
    d1_y = sp.diags([-0.5, 0.5], offsets=[-1, 1], shape=(ny, ny), format="csr") / (ys[1] - ys[0])
    Dx = sp.kron(d1_x, sp.eye(ny, format="csr"), format="csr")
    Dy = sp.kron(sp.eye(nx, format="csr"), d1_y, format="csr")
    G_rot = so2_rotation_generator(X, Y, Dx, Dy, center=(0.0, 0.0))

    eq = Equation(shape=(nx, ny))
    u0 = np.exp(-2.0 * ((X - 0.3) ** 2 + Y**2))
    eq.u = u0.copy()

    fc = FreezingConstraint(eq, generators=[G_rot], u_ref=u0.ravel())
    fc.u = np.array([0.7])
    group = EquationGroup([eq, fc])

    u_test = group.u.copy()
    u_test[group.idx[eq]] += 0.05 * np.sin(X * Y).ravel()
    J_ana = fc.jacobian(u_test).toarray()

    # Finite-difference verification of the analytical Jacobian
    eps = 1e-7
    J_fd = np.zeros_like(J_ana)
    for j in range(u_test.size):
        du = np.zeros_like(u_test)
        du[j] = eps
        J_fd[:, j] = (fc.rhs(u_test + du) - fc.rhs(u_test - du)) / (2.0 * eps)
    np.testing.assert_allclose(J_ana, J_fd, atol=1e-6, rtol=1e-5)

    # Residual of phase condition vanishes when u == u_ref
    u_ref_full = group.u.copy()
    u_ref_full[group.idx[fc]] = 0.0
    np.testing.assert_allclose(fc.rhs(u_ref_full), 0.0, atol=1e-14)


def test_observables_events_checkpoint_and_diagram_storage(tmp_path: Path) -> None:
    """Verify ObservableRecorder, EventEmitter, CheckpointPolicy, and NPZ+JSON roundtrip."""
    rec = ObservableRecorder(
        {
            "p_sq": lambda prob: float(prob.p) ** 2,
            "twice_norm": lambda prob: 2.0 * float(prob.norm),
        }
    )

    class _Dummy:
        def __init__(self, p: float, norm: float) -> None:
            self.p = p
            self.norm = norm

    obs = rec.record(_Dummy(3.0, 4.0))
    assert obs == {"p_sq": 9.0, "twice_norm": 8.0}

    seen: list[str] = []
    emitter = EventEmitter()
    emitter.on("step", lambda e: seen.append(f"step:{e.step}"))
    emitter.on("*", lambda e: seen.append(f"any:{e.kind}"))
    ev = ContinuationEvent(kind="step", step=2, parameter=1.5, norm=0.8, branch_id=1, observables=obs)
    emitter.emit(ev)
    assert seen == ["step:2", "any:step"]
    parsed = json.loads(ev.to_json())
    assert parsed["observables"]["p_sq"] == 9.0
    assert parsed["parameter"] == 1.5

    policy = CheckpointPolicy(every_n_steps=5, keep_bifurcations=True)
    assert policy.should_save_state(0) is True
    assert policy.should_save_state(3) is False
    assert policy.should_save_state(3, is_bifurcation=True) is True
    assert policy.should_save_state(10) is True

    # Build a diagram with observables, bifurcation metadata, and uniform numeric state arrays
    diag = BifurcationDiagram()
    diag.parameter_name = "mu"
    diag.norm_name = "L2"
    diag.xlim = (-1.0, 5.0)
    b = diag.active_branch
    for idx, (p_val, norm_val, n_unst, btype) in enumerate([(0.0, 0.0, 0, ""), (1.0, 0.5, 1, "BP"), (2.0, 1.2, 1, "")]):
        s = Solution()
        s.id = 100 + idx
        s.p = p_val
        s.norm = norm_val
        s.nunstable_eigenvalues = n_unst
        s.nunstable_imaginary_eigenvalues = 0
        s.tangent_p = 0.9 if idx < 2 else -0.4
        s.observables = {"energy": p_val * norm_val, "max_u": norm_val}
        if btype:
            s._bifurcation_type = btype
        s.data = {"u": np.array([p_val, norm_val], dtype=np.float64)}
        b.add_solution_point(s)

    out = save_diagram(diag, tmp_path / "diagram.npz", include_states=True)
    assert out.exists()

    loaded = load_diagram(out)
    assert loaded.parameter_name == "mu"
    assert loaded.norm_name == "L2"
    assert loaded.xlim == (-1.0, 5.0)
    assert len(loaded.branches) == 1
    lb = loaded.branches[0]
    assert len(lb.solutions) == 3
    np.testing.assert_allclose(lb.parameter_vals(), [0.0, 1.0, 2.0])
    np.testing.assert_allclose(lb.norm_vals(), [0.0, 0.5, 1.2])
    assert lb.solutions[1].observables["energy"] == pytest.approx(0.5)
    assert lb.solutions[1].bifurcation_type() == "BP"
    np.testing.assert_allclose(lb.solutions[2].data["u"], [2.0, 1.2])


@pytest.mark.parametrize(
    ("pkg", "fmt", "filename"),
    [
        ("h5py", "hdf5", "diagram.h5"),
        ("zarr", "zarr", "diagram.zarr"),
    ],
)
def test_diagram_storage_optional_backends(tmp_path: Path, pkg: str, fmt: str, filename: str) -> None:
    """Verify HDF5 and Zarr diagram persistence roundtrips when optional extras are installed."""
    pytest.importorskip(pkg)
    diag = BifurcationDiagram()
    diag.parameter_name = "lam"
    diag.norm_name = "L2"
    for idx, (p_val, n_val) in enumerate([(0.0, 0.1), (1.0, 0.8)]):
        sol = Solution()
        sol.id = 200 + idx
        sol.p = p_val
        sol.norm = n_val
        sol.nunstable_eigenvalues = idx
        sol.observables = {"energy": p_val + n_val}
        sol.data = {"u": np.array([p_val, n_val], dtype=np.float64)}
        diag.active_branch.add_solution_point(sol)

    out = save_diagram(diag, tmp_path / filename, format=fmt, include_states=True)  # type: ignore[arg-type]
    assert out.exists()

    loaded = load_diagram(out, format=fmt)  # type: ignore[arg-type]
    assert loaded.parameter_name == "lam"
    assert len(loaded.active_branch.solutions) == 2
    assert loaded.active_branch.solutions[1].observables["energy"] == pytest.approx(1.8)
    np.testing.assert_allclose(loaded.active_branch.solutions[1].data["u"], [1.0, 0.8])


def test_continuation_problem_auto_fires_step_hooks(tmp_path: Path) -> None:
    """ContinuationProblem.continuation_step automatically invokes recorder, policy, and emitter."""
    from bice import ContinuationProblem, ParameterSet

    prob = ContinuationProblem(
        F=lambda u, p: p["r"] * u - u**3,
        u0=np.array([1.0]),
        params=ParameterSet(r=1.0),
        param="r",
    )
    prob.continuation_stepper.ds = 0.2
    prob.observable_recorder = ObservableRecorder({"u_sq": lambda pr: float(pr.u[0] ** 2)})
    prob.checkpoint_policy = CheckpointPolicy(every_n_steps=2, keep_bifurcations=True, checkpoint_dir=tmp_path, format="npz")
    events: list[ContinuationEvent] = []
    emitter = EventEmitter()
    emitter.on("step", events.append)
    emitter.on("checkpoint", events.append)
    prob.event_emitter = emitter

    prob.continuation_step()  # step 0 -> keep state & checkpoint
    prob.continuation_step()  # step 1 -> drop state, no checkpoint
    prob.continuation_step()  # step 2 -> keep state & checkpoint

    sols = prob.bifurcation_diagram.active_branch.solutions
    assert len(sols) == 3
    assert "u_sq" in sols[0].observables
    assert sols[0].data != {}
    assert sols[1].data == {}
    assert sols[2].data != {}

    step_events = [e for e in events if e.kind == "step"]
    ckpt_events = [e for e in events if e.kind == "checkpoint"]
    assert len(step_events) == 3
    assert len(ckpt_events) == 2
    assert Path(ckpt_events[0].extra["path"]).exists()


def test_ui_contract_json_helpers_and_schema_version() -> None:
    """Verify diagram_to_summary_dict, solution_state_to_dict, and event schema_version."""
    from bice import SCHEMA_VERSION, diagram_to_summary_dict, solution_state_to_dict

    diag = BifurcationDiagram()
    diag.parameter_name = "mu"
    diag.norm_name = "L2"
    sol = Solution()
    sol.id = 7
    sol.p = 1.25
    sol.norm = 0.5
    sol.nunstable_eigenvalues = 0
    sol.observables = {"energy": 0.42}
    sol.data = {
        "u": np.array([1.0, 2.0], dtype=np.float64),
        "mode": np.array([1.0 + 0.5j, -0.5 + 1.0j], dtype=np.complex128),
    }
    diag.active_branch.add_solution_point(sol)

    summary = diagram_to_summary_dict(diag)
    summary_roundtrip = json.loads(json.dumps(summary))
    assert summary_roundtrip["schema_version"] == SCHEMA_VERSION
    assert summary_roundtrip["branches"][0]["observables"]["energy"] == [0.42]
    assert summary_roundtrip["branches"][0]["state_keys"] == ["mode", "u"]

    detail = solution_state_to_dict(sol)
    detail_roundtrip = json.loads(json.dumps(detail))
    assert detail_roundtrip["schema_version"] == SCHEMA_VERSION
    assert detail_roundtrip["state"]["u"] == {"dtype": "real", "shape": [2], "values": [1.0, 2.0]}
    assert detail_roundtrip["state"]["mode"]["dtype"] == "complex"
    assert detail_roundtrip["state"]["mode"]["imag"] == [0.5, 1.0]

    ev = ContinuationEvent(kind="step", step=1, parameter=1.25, norm=0.5, branch_id=diag.active_branch.id)
    assert json.loads(ev.to_json())["schema_version"] == SCHEMA_VERSION
