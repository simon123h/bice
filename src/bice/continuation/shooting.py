"""Pluggable multiple shooting and Fourier harmonic balance for periodic orbit continuation."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Protocol, cast, runtime_checkable

import numpy as np
import scipy.integrate
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from bice.core.derivatives import FD_EPS_CENTRAL, dense_fd_jacobian, directional_jvp
from bice.core.types import Array, Matrix, RealArray

from .collocation import periodic_qr_floquet_multipliers

if TYPE_CHECKING:
    from bice.core.continuation_problem import ContinuationProblem, ParameterLens


@runtime_checkable
class TimeIntegratorProtocol(Protocol):
    """
    Library-agnostic protocol for pluggable ODE time integrators (ADR 006).

    Allows :class:`MultipleShootingProblem` to interface cleanly with
    ``scipy.integrate``, Diffrax, SUNDIALS/Assimulo, or custom integrators
    without locking ``bice`` to any single time-stepping library.
    """

    def integrate(
        self,
        rhs: Callable[[float, Array], Array],
        u0: Array,
        t_span: tuple[float, float],
        jac: Callable[[float, Array], Matrix] | None = None,
    ) -> Array:
        """Integrate ``du/dt = rhs(t, u)`` from ``t_span[0]`` to ``t_span[1]`` and return ``u(t_span[1])``."""
        ...


class ScipyIntegrator:
    """Adapter wrapping ``scipy.integrate.solve_ivp`` for :class:`TimeIntegratorProtocol`."""

    def __init__(
        self,
        method: str = "DOP853",
        rtol: float = 1e-9,
        atol: float = 1e-11,
    ) -> None:
        """
        Initialize a ScipyIntegrator.

        Parameters
        ----------
        method
            ``scipy.integrate.solve_ivp`` method (e.g., ``"DOP853"``, ``"RK45"``,
            ``"Radau"``, or ``"BDF"`` for stiff systems).
        rtol, atol
            Relative and absolute integration tolerances.
        """
        self.method = method
        self.rtol = rtol
        self.atol = atol

    def integrate(
        self,
        rhs: Callable[[float, Array], Array],
        u0: Array,
        t_span: tuple[float, float],
        jac: Callable[[float, Array], Matrix] | None = None,
    ) -> Array:
        """Integrate with ``scipy.integrate.solve_ivp`` and return the endpoint state."""
        t0, t1 = float(t_span[0]), float(t_span[1])
        if t1 == t0:
            return np.asarray(u0, dtype=np.float64).ravel().copy()
        kwargs: dict[str, Any] = {"method": self.method, "rtol": self.rtol, "atol": self.atol}
        if jac is not None and self.method in ("Radau", "BDF"):
            kwargs["jac"] = jac
        sol = scipy.integrate.solve_ivp(
            rhs,
            (t0, t1),
            np.asarray(u0, dtype=np.float64).ravel(),
            **kwargs,
        )
        if not sol.success:
            raise RuntimeError(f"ScipyIntegrator({self.method}) failed: {sol.message}")
        return np.asarray(sol.y[:, -1], dtype=np.float64).ravel()


class MultipleShootingProblem:
    """
    Single and multiple shooting periodic orbit solver backed by a pluggable time integrator.

    Partitions the period ``T`` into ``M`` equal sub-intervals ``T / M`` with
    section states ``s_0, ..., s_{M-1} in R^N`` and solves::

        phi(s_k, T / M; p) - s_{(k + 1) mod M} = 0,   k = 0, ..., M - 1
        <s_0 - s_{0,ref}, F(s_{0,ref}, p_ref)> = 0

    Well-suited for large or stiff ODEs/PDEs where assembling a full space-time
    collocation Jacobian is prohibitive, since matrix-free monodromy products
    require only directional time integrations.
    """

    def __init__(
        self,
        F: Callable[[Array, Any], Array],
        N: int,
        params: Any,
        param: str | ParameterLens | None = None,
        M: int = 4,
        integrator: TimeIntegratorProtocol | None = None,
        J: Callable[[Array, Any], Matrix] | None = None,
    ) -> None:
        """
        Initialize a MultipleShootingProblem.

        Parameters
        ----------
        F
            Autonomous vector field ``F(u, params) -> Array``.
        N
            State dimension.
        params
            Parameter container.
        param
            Active continuation parameter selector.
        M
            Number of shooting sections (``M = 1`` is single shooting).
        integrator
            Pluggable time integrator conforming to :class:`TimeIntegratorProtocol`
            (defaults to :class:`ScipyIntegrator`).
        J
            Optional state Jacobian ``J(u, params) -> Matrix`` (passed to stiff integrators).
        """
        from bice.core.continuation_problem import _resolve_lens

        if M < 1:
            raise ValueError(f"Number of shooting sections M must be >= 1, got {M}.")
        self.F = F
        self.N = N
        self.M = M
        self.J = J
        self.params: Any = params.copy() if hasattr(params, "copy") else params
        self.lens: ParameterLens = _resolve_lens(self.params, param)
        self.integrator: TimeIntegratorProtocol = integrator if integrator is not None else ScipyIntegrator()

        self.s0_ref: Array = np.zeros(N, dtype=np.float64)
        self.f0_ref: Array = np.zeros(N, dtype=np.float64)

    @property
    def ndofs(self) -> int:
        """Total number of unknowns: ``M * N + 1``."""
        return self.M * self.N + 1

    def flow(self, u0: Array, dt: float, params: Any | None = None) -> Array:
        """Integrate ``du/dt = F(u, params)`` forward by ``dt`` from ``u0``."""
        p_obj = self.params if params is None else params

        def _rhs(_t: float, y: Array) -> Array:
            return np.asarray(self.F(y, p_obj), dtype=np.float64).ravel()

        jac_cb: Callable[[float, Array], Matrix] | None = None
        if self.J is not None:
            user_j = self.J

            def _jac(_t: float, y: Array) -> Matrix:
                return user_j(y, p_obj)

            jac_cb = _jac

        return self.integrator.integrate(_rhs, u0, (0.0, float(dt)), jac=jac_cb)

    def pack_sections(self, u0: Array, T: float, params: Any | None = None) -> Array:
        """
        Generate initial ``M`` shooting sections by integrating ``u0`` over ``[0, T]``.

        Parameters
        ----------
        u0
            Point on (or near) the periodic orbit.
        T
            Initial period estimate.
        params
            Optional parameter container.

        Returns
        -------
        Array
            Packed shooting vector ``[s_0, ..., s_{M-1}, T]``.
        """
        p_obj = self.params if params is None else params
        dt = float(T) / self.M
        sections: list[Array] = [np.asarray(u0, dtype=np.float64).ravel().copy()]
        for _ in range(self.M - 1):
            sections.append(self.flow(sections[-1], dt, p_obj))
        U = np.append(np.concatenate(sections), float(T))
        self.update_phase_reference(U, p_obj)
        return U

    def unpack_sections(self, U: Array) -> tuple[Array, float]:
        """Unpack ``U`` into ``(sections, T)`` where ``sections`` has shape ``(M, N)``."""
        return np.asarray(U[:-1], dtype=np.float64).reshape((self.M, self.N)), float(U[-1])

    def update_phase_reference(self, U: Array, params: Any | None = None) -> None:
        """Update the Poincaré phase-condition reference point and tangent ``F(s0_ref, p)``."""
        p_obj = self.params if params is None else params
        self.s0_ref = np.asarray(U[: self.N], dtype=np.float64).copy()
        self.f0_ref = np.asarray(self.F(self.s0_ref, p_obj), dtype=np.float64).ravel()

    def rhs(self, U: Array, params: Any | None = None) -> Array:
        """Evaluate multiple-shooting matching residuals and Poincaré phase condition."""
        p_obj = self.params if params is None else params
        sections, T = self.unpack_sections(U)
        dt = T / self.M
        res = np.zeros(self.ndofs, dtype=np.float64)
        for k in range(self.M):
            end_k = self.flow(sections[k], dt, p_obj)
            s_next = sections[(k + 1) % self.M]
            res[k * self.N : (k + 1) * self.N] = end_k - s_next
        res[-1] = float(np.dot(sections[0] - self.s0_ref, self.f0_ref))
        return res

    def section_propagators(self, U: Array, params: Any | None = None) -> list[np.ndarray]:
        """Compute per-section sensitivity matrices ``P_k = D_{s_k} phi(s_k, T/M; p)``."""
        p_obj = self.params if params is None else params
        sections, T = self.unpack_sections(U)
        dt = T / self.M
        props: list[np.ndarray] = []

        def _flow_dt(s: Array) -> Array:
            return self.flow(s, dt, p_obj)

        for k in range(self.M):
            Pk = dense_fd_jacobian(_flow_dt, sections[k], method="central", eps=1e-6)
            props.append(np.asarray(Pk, dtype=np.float64))
        return props

    def jacobian(self, U: Array, params: Any | None = None) -> sp.csr_matrix:
        """Assemble the sparse cyclic block Jacobian of the multiple-shooting system."""
        p_obj = self.params if params is None else params
        sections, T = self.unpack_sections(U)
        dt = T / self.M
        props = self.section_propagators(U, p_obj)
        N, M = self.N, self.M

        J = sp.lil_matrix((self.ndofs, self.ndofs), dtype=np.float64)
        I_N = np.eye(N, dtype=np.float64)
        for k in range(M):
            r0, r1 = k * N, (k + 1) * N
            c_next = ((k + 1) % M) * N
            if M == 1:
                J[r0:r1, r0:r1] = props[k] - I_N
            else:
                J[r0:r1, r0:r1] = props[k]
                J[r0:r1, c_next : c_next + N] = -I_N
            # Exact analytical derivative d/dT phi(s_k, T/M) = (1/M) * F(phi(s_k, T/M), p)
            end_k = self.flow(sections[k], dt, p_obj)
            J[r0:r1, -1] = (np.asarray(self.F(end_k, p_obj), dtype=np.float64).ravel() / M).reshape((N, 1))

        J[-1, :N] = self.f0_ref
        return J.tocsr()

    def monodromy_operator(self, U: Array, params: Any | None = None, eps: float = 1e-6) -> spla.LinearOperator:
        """
        Return a matrix-free ``LinearOperator`` for the shooting monodromy map ``Phi(T)``.

        Applies ``v -> D_{s_0} phi(s_0, T; p) v`` via directional central
        differencing of the time integrator (requiring only 2 orbit integrations
        per matvec, independent of ``N``).
        """
        p_obj = self.params if params is None else params
        sections, T = self.unpack_sections(U)
        s0 = sections[0]

        def matvec(v: Array) -> Array:
            return directional_jvp(lambda s: self.flow(s, T, p_obj), s0, np.asarray(v, dtype=np.float64), eps=eps)

        return spla.LinearOperator(shape=(self.N, self.N), matvec=matvec, dtype=np.float64)

    def floquet_multipliers(self, U: Array, params: Any | None = None, k: int = 20) -> Array:
        """Compute Floquet multipliers via Periodic QR (small ``N``) or matrix-free ARPACK."""
        k_req = min(k, self.N)
        if self.N <= 80 or k_req >= self.N - 1:
            props = self.section_propagators(U, params)
            return periodic_qr_floquet_multipliers(props)[:k_req]
        op = self.monodromy_operator(U, params)
        evals, _ = spla.eigs(op, k=k_req, which="LM")
        idx = np.argsort(np.abs(evals))[::-1]
        return cast(Array, np.asarray(evals[idx], dtype=np.complex128))

    def to_continuation_problem(
        self,
        U0: Array,
        norm: Callable[[Array, Any], float] | None = None,
    ) -> ContinuationProblem:
        """Wrap the multiple-shooting system in a :class:`ContinuationProblem`."""
        from bice.core.continuation_problem import ContinuationProblem

        self.update_phase_reference(U0)

        def default_norm(U: Array, _p: Any) -> float:
            secs, _ = self.unpack_sections(U)
            return float(np.sqrt(np.mean(np.sum(secs**2, axis=1))))

        prob = ContinuationProblem(
            F=self.rhs,
            u0=U0,
            params=self.params,
            param=self.lens,
            J=self.jacobian,
            norm=norm if norm is not None else default_norm,
        )
        prob.settings.neigs = 0
        return prob


def fourier_diff_matrix(nt: int) -> np.ndarray:
    """
    Build the exact periodic Fourier spectral differentiation matrix on ``[0, 1)`` with ``nt`` nodes.

    Differentiates trigonometric polynomials of degree ``<= (nt - 1) // 2`` to
    machine precision.
    """
    # Compute D via rfft/irfft of unit basis vectors (exact and handles both odd/even nt cleanly)
    freqs = 2.0 * np.pi * np.fft.rfftfreq(nt, d=1.0 / nt)
    if nt % 2 == 0:
        freqs[-1] = 0.0  # Nyquist mode derivative is zero for real trigonometric interpolation
    eye = np.eye(nt, dtype=np.float64)
    D = np.fft.irfft(1j * freqs[None, :] * np.fft.rfft(eye, axis=1), n=nt, axis=1).T
    return np.asarray(D, dtype=np.float64)


class HarmonicBalanceProblem:
    """
    Fourier spectral collocation (Harmonic Balance) solver for smooth periodic orbits.

    Represents the periodic orbit with ``K`` harmonics on ``Nt = 2K + 1``
    equispaced periodic time nodes in ``[0, 1)`` using exact Fourier spectral
    differentiation (exponential convergence for analytic orbits near Hopf
    bifurcations).
    """

    def __init__(
        self,
        F: Callable[[Array, Any], Array],
        N: int,
        params: Any,
        param: str | ParameterLens | None = None,
        n_harmonics: int = 8,
        J: Callable[[Array, Any], Matrix] | None = None,
        M: Matrix | Callable[[Array, Any], Matrix] | None = None,
    ) -> None:
        """
        Initialize a HarmonicBalanceProblem.

        Parameters
        ----------
        F
            Vector field ``F(u, params) -> Array``.
        N
            State dimension.
        params
            Parameter container.
        param
            Active continuation parameter selector.
        n_harmonics
            Number of Fourier harmonics ``K`` (uses ``Nt = 2K + 1`` time nodes).
        J
            Optional state Jacobian ``J(u, params) -> Matrix``.
        M
            Optional mass matrix (defaults to identity).
        """
        from bice.core.continuation_problem import _resolve_lens

        if n_harmonics < 1:
            raise ValueError(f"n_harmonics must be >= 1, got {n_harmonics}.")
        self.F = F
        self.N = N
        self.J = J
        self.M = M
        self.n_harmonics = n_harmonics
        self.Nt = 2 * n_harmonics + 1
        self.params: Any = params.copy() if hasattr(params, "copy") else params
        self.lens: ParameterLens = _resolve_lens(self.params, param)

        self.t: RealArray = np.linspace(0.0, 1.0, self.Nt, endpoint=False, dtype=np.float64)
        self.D: np.ndarray = fourier_diff_matrix(self.Nt)
        self.u_ref: Array = np.zeros(self.Nt * self.N, dtype=np.float64)
        self.du_ref: Array = np.zeros((self.Nt, self.N), dtype=np.float64)

    @property
    def ndofs(self) -> int:
        """Total number of unknowns: ``Nt * N + 1``."""
        return self.Nt * self.N + 1

    def pack_orbit(self, orbit_func: Callable[[float], Array] | Array, T: float) -> Array:
        """Pack an initial orbit callable or ``(Nt, N)`` array together with period ``T``."""
        if callable(orbit_func):
            samples = np.vstack([np.asarray(orbit_func(float(tau)), dtype=np.float64).ravel() for tau in self.t])
        else:
            samples = np.asarray(orbit_func, dtype=np.float64).reshape((self.Nt, self.N))
        U = np.append(samples.ravel(), float(T))
        self.update_phase_reference(U)
        return U

    def unpack_orbit(self, U: Array) -> tuple[RealArray, float]:
        """Return ``(u_samples, T)`` where ``u_samples`` has shape ``(Nt, N)``."""
        return np.asarray(U[:-1], dtype=np.float64).reshape((self.Nt, self.N)), float(U[-1])

    def fourier_coefficients(self, U: Array) -> Array:
        """Return the ``rfft`` harmonic coefficients of shape ``(n_harmonics + 1, N)``."""
        samples, _ = self.unpack_orbit(U)
        return cast(Array, np.fft.rfft(np.asarray(samples, dtype=np.float64), axis=0) / self.Nt)

    def update_phase_reference(self, U: Array) -> None:
        """Update integral phase-condition reference orbit and spectral derivative."""
        samples, _ = self.unpack_orbit(U)
        self.u_ref = U[:-1].copy()
        self.du_ref = self.D @ samples

    def _mass_matrix(self, u_sample: Array, params: Any) -> Matrix:
        if self.M is None:
            return sp.eye(self.N, format="csr")
        if callable(self.M):
            return self.M(u_sample, params)
        return self.M

    def _jac_u(self, u_pt: Array, params: Any) -> Matrix:
        if self.J is not None:
            return self.J(u_pt, params)
        return dense_fd_jacobian(lambda x: np.asarray(self.F(x, params), dtype=np.float64).ravel(), u_pt, method="central")

    def rhs(self, U: Array, params: Any | None = None) -> Array:
        """Evaluate Fourier collocation residuals ``T F(u_i, p) - M (D u)_i = 0`` and phase condition."""
        p_obj = self.params if params is None else params
        samples, T = self.unpack_orbit(U)
        du = self.D @ samples
        M = self._mass_matrix(samples[0], p_obj)
        ref_samples = self.u_ref.reshape((self.Nt, self.N))

        res = np.zeros(self.ndofs, dtype=np.float64)
        phase = 0.0
        for i in range(self.Nt):
            f_i = np.asarray(self.F(samples[i], p_obj), dtype=np.float64).ravel()
            res[i * self.N : (i + 1) * self.N] = T * f_i - np.asarray(M.dot(du[i]), dtype=np.float64).ravel()
            phase += float(np.dot(samples[i] - ref_samples[i], self.du_ref[i])) / self.Nt
        res[-1] = phase
        return res

    def jacobian(self, U: Array, params: Any | None = None) -> sp.csr_matrix:
        """Assemble the exact Jacobian of the Harmonic Balance system."""
        p_obj = self.params if params is None else params
        samples, T = self.unpack_orbit(U)
        M = sp.csr_matrix(self._mass_matrix(samples[0], p_obj))

        jac_blocks = [T * sp.csr_matrix(self._jac_u(samples[i], p_obj)) for i in range(self.Nt)]
        d_bulk_du = sp.block_diag(jac_blocks, format="csr") - sp.kron(sp.csr_matrix(self.D), M, format="csr")
        d_bulk_dT = sp.csr_matrix(
            np.concatenate([np.asarray(self.F(samples[i], p_obj), dtype=np.float64).ravel() for i in range(self.Nt)])
        ).T
        d_phase_du = sp.csr_matrix((self.du_ref / self.Nt).ravel())
        d_phase_dT = sp.csr_matrix((1, 1))
        return sp.csr_matrix(sp.bmat([[d_bulk_du, d_bulk_dT], [d_phase_du, d_phase_dT]], format="csr"))

    def floquet_multipliers(self, U: Array, params: Any | None = None, k: int = 20) -> Array:
        """Compute Floquet multipliers via Periodic QR of Crank-Nicolson interval propagators."""
        p_obj = self.params if params is None else params
        samples, T = self.unpack_orbit(U)
        M_raw = self._mass_matrix(samples[0], p_obj)
        M_d = M_raw.toarray() if isinstance(M_raw, sp.spmatrix) else np.asarray(M_raw, dtype=np.float64)
        jacs = [
            (J.toarray() if isinstance(J, sp.spmatrix) else np.asarray(J, dtype=np.float64))
            for J in (self._jac_u(samples[i], p_obj) for i in range(self.Nt))
        ]
        dt = T / self.Nt
        props: list[np.ndarray] = []
        for i in range(self.Nt):
            J_curr = jacs[i]
            J_next = jacs[(i + 1) % self.Nt]
            P_i = np.linalg.solve(M_d - 0.5 * dt * J_next, M_d + 0.5 * dt * J_curr)
            props.append(np.asarray(P_i, dtype=np.float64))
        return periodic_qr_floquet_multipliers(props)[: min(k, self.N)]

    def to_continuation_problem(
        self,
        U0: Array,
        norm: Callable[[Array, Any], float] | None = None,
    ) -> ContinuationProblem:
        """Wrap the Harmonic Balance system in a :class:`ContinuationProblem`."""
        from bice.core.continuation_problem import ContinuationProblem

        self.update_phase_reference(U0)

        def default_norm(U: Array, _p: Any) -> float:
            samples, _ = self.unpack_orbit(U)
            return float(np.sqrt(np.mean(np.sum(samples**2, axis=1))))

        def _hb_dfdp(U: Array, p_obj: Any) -> Array:
            p_val = self.lens.get(p_obj)
            hp = FD_EPS_CENTRAL * max(1.0, abs(p_val))
            p_plus = self.lens.with_value(p_obj, p_val + hp)
            p_minus = self.lens.with_value(p_obj, p_val - hp)
            return cast(Array, (self.rhs(U, p_plus) - self.rhs(U, p_minus)) / (2.0 * hp))

        prob = ContinuationProblem(
            F=self.rhs,
            u0=U0,
            params=self.params,
            param=self.lens,
            J=self.jacobian,
            dFdp=_hb_dfdp,
            norm=norm if norm is not None else default_norm,
        )
        prob.settings.neigs = 0
        return prob
