"""Time-periodic orbit handling."""

from __future__ import annotations

from typing import cast

import numpy as np
import scipy.linalg
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from bice.core.derivatives import fornberg_weights
from bice.core.equation import Equation
from bice.core.profiling import profile
from bice.core.types import Array, Axes, DataDict, Matrix, RealArray


class TimePeriodicOrbitHandler(Equation):
    """
    Handles equations with implicit time-stepping on a periodic time-mesh.

    The TimePeriodicOrbitHandler is an Equation that has an implicit
    time-stepping on a periodic time-mesh of (unknown) period length T.
    In a Problem, it can be used for solving periodic orbits, e.g. in a
    Hopf continuation. The referenced equation *should not* simultaneously
    be part of the problem.
    """

    # reference equation, initial guess for period length, initial number of points in
    # time
    def __init__(self, reference_equation: Equation, T: float, Nt: int) -> None:
        """
        Initialize the TimePeriodicOrbitHandler.

        Parameters
        ----------
        reference_equation
            The equation to solve the orbit for.
        T
            Initial guess for the period.
        Nt
            Initial number of time steps.
        """
        super().__init__(shape=(Nt * reference_equation.ndofs + 1))
        # which equation to treat?
        self.ref_eq = reference_equation
        # the list of considered timesteps (in normalized time t' = t / T, summing to 1)
        self.dt: RealArray = np.repeat(1.0 / Nt, Nt)
        # the vector of unknowns: unknowns of the reference equation for every timestep
        u1 = np.tile(self.ref_eq.u.ravel(), Nt)
        # the period is also an unknown, append it to u
        self.u = np.append(u1, T)
        # the finite differences matrix to compute the temporal derivative du/dt from
        # given u[t]
        self.ddt = self.build_ddt_matrix()
        # cache for storing the Jacobians J[u, t_i] = d(ref_eq.rhs)/du for each point
        # in time t_i
        self._jacobian_cache: list[Matrix] = []

    @property
    def T(self) -> float:
        """
        Access the period length.

        Returns
        -------
        float
            The period length.
        """
        return float(self.u[-1])

    @T.setter
    def T(self, v: float) -> None:
        """
        Set the period length.

        Parameters
        ----------
        v
            The new period length.
        """
        self.u[-1] = v

    @property
    def t(self) -> RealArray:
        """
        Return the temporal domain vector in normalized time [0, 1).

        Node ``i`` sits at ``sum_{k < i} dt[k]``, so ``dt[i]`` is the interval
        length from node ``i`` to node ``(i + 1) % Nt``.

        Returns
        -------
        RealArray
            The cumulative normalized time coordinates.
        """
        return np.concatenate(([0.0], np.cumsum(self.dt[:-1])))

    @property
    def Nt(self) -> int:
        """
        Return the number of points in time.

        Returns
        -------
        int
            Number of time steps.
        """
        return len(self.dt)

    def u_orbit(self) -> Array:
        """
        Return the unknowns in separate arrays for each point in time.

        Returns
        -------
        Array
            The reshaped unknowns array of shape (Nt, *ref_eq.shape).
        """
        # split the period and reshape to (Nt, *ref_eq.shape)
        return self.u[:-1].reshape((self.Nt, *self.ref_eq.shape))

    def build_ddt_matrix(self, order: int = 8) -> sp.csr_matrix:
        """
        Build the periodic time-derivative operator d/dt' on ``self.dt``.

        Uses Fornberg's algorithm so both uniform and non-uniform periodic
        time grids are supported with high accuracy.

        Parameters
        ----------
        order
            Desired even accuracy order of the central finite-difference stencil
            (automatically capped to ``Nt - 1`` if ``Nt`` is small).

        Returns
        -------
        sp.csr_matrix
            The sparse periodic differentiation matrix of shape ``(Nt, Nt)``.
        """
        Nt = self.Nt
        if Nt < 3:
            raise ValueError(f"Need at least 3 time points for periodic differentiation, got {Nt}.")
        half_width = max(1, min(order // 2, (Nt - 1) // 2))
        dt = np.asarray(self.dt, dtype=np.float64)

        rows: list[int] = []
        cols: list[int] = []
        data: list[float] = []

        for i in range(Nt):
            # Signed periodic coordinate offsets relative to node i
            # dt[k] is the step length from node k to node (k + 1) % Nt
            neg_offsets: list[float] = []
            acc = 0.0
            for step in range(1, half_width + 1):
                acc -= dt[(i - step) % Nt]
                neg_offsets.append(acc)
            neg_offsets.reverse()

            pos_offsets: list[float] = []
            acc = 0.0
            for step in range(half_width):
                acc += dt[(i + step) % Nt]
                pos_offsets.append(acc)

            offsets = np.array(neg_offsets + [0.0] + pos_offsets, dtype=np.float64)
            weights = fornberg_weights(x=offsets, x0=0.0, n=1)
            stencil_cols = [(i + m) % Nt for m in range(-half_width, half_width + 1)]

            rows.extend([i] * len(stencil_cols))
            cols.extend(stencil_cols)
            data.extend(weights.tolist())

        return sp.csr_matrix((data, (rows, cols)), shape=(Nt, Nt))

    @profile
    def rhs(self, u: Array) -> Array:
        """
        Calculate the rhs of the full system of equations.

        Parameters
        ----------
        u
            The vector of unknowns (including period T).

        Returns
        -------
        Array
            The residuals.
        """
        # number of unknowns of a single equation
        N = self.ref_eq.ndofs
        # split the unknowns into period length and u's per timestep
        T = u[-1]
        u_flat = u[:-1].reshape((self.Nt, N))
        u_shaped = u[:-1].reshape((self.Nt, *self.ref_eq.shape))
        # calculate the time derivative using FD
        dudt = self.ddt.dot(u_flat) / T
        # same for the old variables
        T_old = self.u[-1]
        u_old_flat = self.u[:-1].reshape((self.Nt, N))
        dudt_old = self.ddt.dot(u_old_flat) / T_old
        # mass matrix
        M = self.ref_eq.mass_matrix()
        # setup empty result vector
        res = np.zeros(self.ndofs, dtype=u.dtype)
        # add the rhs contributions for each timestep
        for i in range(self.Nt):
            # 0 = rhs(u) - M * dudt for each u(t_i)
            res[i * N : (i + 1) * N] = self.ref_eq.rhs(u_shaped[i]).ravel() - M.dot(dudt[i])
            # phase condition: \int_0^1 dt <u, dudt_old> = 0
            res[-1] += np.dot(u_flat[i], dudt_old[i]) * self.dt[i]
        return res

    @profile
    def jacobian(self, u: Array) -> sp.csr_matrix:
        """
        Calculate the Jacobian of rhs(u).

        Parameters
        ----------
        u
            The vector of unknowns.

        Returns
        -------
        sp.csr_matrix
            The Jacobian matrix.
        """
        N = self.ref_eq.ndofs
        # split the unknowns into period length and u's per timestep
        T = u[-1]
        u_flat = u[:-1].reshape((self.Nt, N))
        u_shaped = u[:-1].reshape((self.Nt, *self.ref_eq.shape))
        # calculate the time derivative
        dudt = self.ddt.dot(u_flat) / T
        # same for the old variables
        T_old = self.u[-1]
        u_old_flat = self.u[:-1].reshape((self.Nt, N))
        dudt_old = self.ddt.dot(u_old_flat) / T_old
        # mass matrix
        M = self.ref_eq.mass_matrix()
        # Jacobian of reference equation for each time step
        # also, cache the Jacobians for later Floquet multiplier computation
        self._jacobian_cache = [sp.csr_matrix(self.ref_eq.jacobian(u_shaped[i])) for i in range(self.Nt)]
        # The different contributions to the jacobian: ((#1, #2), (#3, #4))
        # 1.: bulk equations du: d ( rhs(u) - M*dudt ) / du
        d_bulk_du = sp.block_diag(self._jacobian_cache, format="csr") - sp.kron(self.ddt, M, format="csr") / T
        # 2.: bulk equations dT: d ( rhs(u) - M*dudt ) / dT = + M*dudt / T
        d_bulk_dT = sp.csr_matrix(np.concatenate([M.dot(dudt[i]) / T for i in range(self.Nt)])).T
        # 3.: constraint equation du: d ( \int_0^1 dt <u, dudt_old> = 0 ) / du
        d_cnst_du = sp.csr_matrix(np.concatenate([dudt_old[i] * self.dt[i] for i in range(self.Nt)]))
        # 4.: cnst equation dT: 0
        d_cnst_dT = sp.csr_matrix((1, 1))
        # combine the contributions to the full jacobian and return
        final_jac = sp.bmat([[d_bulk_du, d_bulk_dT], [d_cnst_du, d_cnst_dT]], format="csr")
        return sp.csr_matrix(final_jac)

    def _get_step_jacobians(self, use_cache: bool = True) -> list[sp.csr_matrix]:
        """Return the list of sparse Jacobians J(u(t_i)) for i = 0, ..., Nt - 1."""
        if use_cache and len(self._jacobian_cache) == self.Nt:
            return [sp.csr_matrix(J) for J in self._jacobian_cache]
        u_shaped = self.u[:-1].reshape((self.Nt, *self.ref_eq.shape))
        return [sp.csr_matrix(self.ref_eq.jacobian(u_shaped[i])) for i in range(self.Nt)]

    def monodromy_operator(self, use_cache: bool = True) -> spla.LinearOperator:
        """
        Build a matrix-free LinearOperator for the monodromy map Phi(T).

        Propagates perturbations v(0) -> v(T) of the linearized variational
        equation ``M dv/dt = J(u(t)) v`` over one period using the A-stable
        second-order trapezoidal (Crank-Nicolson) scheme on each interval
        ``h_i = T * dt_i``:

            (M - 0.5 * h_i * J_{i+1}) v_{i+1} = (M + 0.5 * h_i * J_i) v_i

        Sparse LU factorizations of the left-hand side matrices are computed
        once so matrix-free Arnoldi iterations remain O(Nt * nnz).

        Parameters
        ----------
        use_cache
            Whether to reuse cached Jacobians from the last Jacobian evaluation.

        Returns
        -------
        scipy.sparse.linalg.LinearOperator
            Linear operator applying the monodromy matrix to a vector.
        """
        jacs = self._get_step_jacobians(use_cache=use_cache)
        M = sp.csc_matrix(self.ref_eq.mass_matrix())
        N = self.ref_eq.ndofs
        T = self.T
        Nt = self.Nt

        rhs_mats: list[sp.csc_matrix] = []
        lhs_solvers: list[spla.SuperLU] = []
        for i in range(Nt):
            h_i = T * float(self.dt[i])
            J_curr = sp.csc_matrix(jacs[i])
            J_next = sp.csc_matrix(jacs[(i + 1) % Nt])
            rhs_mats.append(sp.csc_matrix(M + 0.5 * h_i * J_curr))
            lhs_solvers.append(spla.splu(sp.csc_matrix(M - 0.5 * h_i * J_next)))

        def matvec(v: Array) -> Array:
            w = np.asarray(v, dtype=np.result_type(v, np.float64)).ravel()
            for rhs_mat, lhs_lu in zip(rhs_mats, lhs_solvers):
                w = lhs_lu.solve(rhs_mat.dot(w))
            return w

        return spla.LinearOperator(shape=(N, N), matvec=matvec, dtype=np.float64)

    def monodromy_matrix(self, use_cache: bool = True) -> Array:
        """
        Calculate the monodromy matrix Phi(T) of the periodic orbit.

        Computed via the product of trapezoidal (Crank-Nicolson) single-step
        propagators for ``M dv/dt = J(u(t)) v`` over one period ``T``:

            P_i = (M - 0.5 * h_i * J_{i+1})^{-1} (M + 0.5 * h_i * J_i)
            Phi(T) = P_{Nt-1} * ... * P_1 * P_0

        Parameters
        ----------
        use_cache
            Whether to use cached Jacobians from the last solving step.

        Returns
        -------
        Array
            The ``(N, N)`` monodromy matrix.
        """
        jacs = self._get_step_jacobians(use_cache=use_cache)
        M = self.ref_eq.mass_matrix()
        M_dense = M.toarray() if isinstance(M, sp.spmatrix) else np.asarray(M, dtype=np.float64)
        N = self.ref_eq.ndofs
        T = self.T
        Nt = self.Nt

        mon_mat = np.eye(N, dtype=np.float64)
        for i in range(Nt):
            h_i = T * float(self.dt[i])
            J_curr = jacs[i].toarray()
            J_next = jacs[(i + 1) % Nt].toarray()
            lhs = M_dense - 0.5 * h_i * J_next
            rhs = (M_dense + 0.5 * h_i * J_curr) @ mon_mat
            mon_mat = scipy.linalg.solve(lhs, rhs)
        return np.asarray(mon_mat, dtype=np.float64)

    def floquet_multipliers(self, k: int = 20, use_cache: bool = True) -> Array:
        """
        Calculate the Floquet multipliers of the periodic orbit.

        The Floquet multipliers are the eigenvalues of the monodromy map
        ``Phi(T)``, sorted by descending modulus ``|mu|``. Complex multipliers
        are preserved (required for Neimark-Sacker / torus bifurcations).

        For small systems (``N < 100`` or ``k >= N - 1``), computes all
        multipliers directly from :meth:`monodromy_matrix`. For larger systems,
        uses matrix-free ARPACK on :meth:`monodromy_operator`.

        Parameters
        ----------
        k
            Maximum number of Floquet multipliers to return.
        use_cache
            Whether to use cached Jacobians.

        Returns
        -------
        Array
            Complex array of Floquet multipliers sorted by descending ``|mu|``.
        """
        N = self.ref_eq.ndofs
        k = min(k, N)
        if N < 100 or k >= N - 1:
            mon_mat = self.monodromy_matrix(use_cache=use_cache)
            eigval = scipy.linalg.eigvals(mon_mat)
            idx = np.argsort(np.abs(eigval))[::-1]
            return cast(Array, np.asarray(eigval[idx[:k]]))

        mon_op = self.monodromy_operator(use_cache=use_cache)
        eigval, _ = spla.eigs(mon_op, k=k, which="LM")
        idx = np.argsort(np.abs(eigval))[::-1]
        return cast(Array, np.asarray(eigval[idx]))

    def adapt(
        self,
        min_error: float = 1e-5,
        max_error: float = 1e-3,
        min_steps: int = 10,
        max_steps: int = 10000,
    ) -> tuple[float, float]:
        """
        Adapt the periodic time mesh to the solution while preserving sum(dt) = 1.

        Parameters
        ----------
        min_error
            Lower threshold for coarsening (removing a time point).
        max_error
            Upper threshold for refinement (inserting a midpoint).
        min_steps
            Minimum number of time points to keep.
        max_steps
            Maximum number of time points allowed.

        Returns
        -------
        tuple[float, float]
            ``(min_error_estimate, max_error_estimate)`` before adaption.
        """
        N = self.ref_eq.ndofs
        T = self.u[-1]
        u = self.u[:-1].reshape((self.Nt, N))
        dudt = self.ddt.dot(u)
        error_estimate = np.array([np.linalg.norm(dudt[i]) / max(float(np.linalg.norm(u[i])), 1e-12) for i in range(self.Nt)])
        err_min = float(np.min(error_estimate))
        err_max = float(np.max(error_estimate))

        dt = self.dt.copy()
        i = 0
        while i < len(dt):
            e = error_estimate[i]
            # unrefinement: merge dt[i] into previous interval and remove node i
            if e < min_error and len(dt) > min_steps:
                prev = (i - 1) % len(dt)
                dt[prev] += dt[i]
                u = np.delete(u, i, axis=0)
                dt = np.delete(dt, i)
                error_estimate = np.delete(error_estimate, i)
                continue
            # refinement: split interval [i, i+1] in half
            if e > max_error and len(dt) < max_steps:
                i2 = (i + 1) % len(dt)
                half_dt = 0.5 * dt[i]
                dt[i] = half_dt
                u = np.insert(u, i + 1, 0.5 * (u[i] + u[i2]), axis=0)
                dt = np.insert(dt, i + 1, half_dt)
                error_estimate = np.insert(error_estimate, i + 1, 0.5 * (min_error + max_error))
                i += 2
                continue
            i += 1

        # Normalize dt to keep exact normalized period = 1.0
        dt = dt / np.sum(dt)
        u_new = np.append(u.ravel(), [T])
        self.reshape(len(dt) * N + 1)
        self.u = u_new
        self.dt = dt
        if self.group is not None:
            self.group.map_unknowns()
        self.ddt = self.build_ddt_matrix()
        self._jacobian_cache = []
        return (err_min, err_max)

    def save(self) -> DataDict:
        """
        Save the state of the equation, including the dt-values.

        Returns
        -------
        dict
            The state dictionary.
        """
        data = super().save()
        data.update({"dt": self.dt})
        return data

    def load(self, data: DataDict) -> None:
        """
        Load the state of the equation, including the dt-values.

        Parameters
        ----------
        data
            The state dictionary.
        """
        self.dt = data["dt"]
        self.ddt = self.build_ddt_matrix()
        self._jacobian_cache = []
        super().load(data)

    def plot(self, ax: Axes) -> None:
        """
        Plot the solutions for different timesteps.

        .. deprecated::
            Use :func:`bice.plot.plot_time_periodic_orbit` instead.

        Parameters
        ----------
        ax
            The matplotlib axes.
        """
        import warnings

        from bice.plot import plot_time_periodic_orbit

        warnings.warn(
            "TimePeriodicOrbitHandler.plot() is deprecated and will be removed in a future release. "
            "Use bice.plot.plot_time_periodic_orbit(handler, ax) instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        plot_time_periodic_orbit(self, ax)
