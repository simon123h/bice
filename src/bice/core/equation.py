"Core Equation classes for the bice package."

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp

from .derivatives import color_sparsity_pattern, dense_fd_jacobian, sparse_fd_jacobian
from .profiling import profile
from .types import Array, Axes, DataDict, Matrix, Shape


class Equation:
    """
    Base class for algebraic (Cauchy) equations.

    Holds equations of the form M du/dt = rhs(u, t, r) where M is the mass matrix,
    u is the vector of unknowns, t is the time and r is a parameter vector.
    This may include ODEs and PDEs. All custom equations must inherit from this
    class and implement the rhs(u) method. Time and parameters are implemented
    as member attributes.

    This is a very fundamental class. Specializations of the Equation class exist
    for covering more intricate types of equations, i.e., particular discretizations
    for spatial fields, e.g., finite difference schemes or pseudospectral methods.

    An equation has a 'shape' that should at all times be equal to the shape of
    the unknowns 'u'.
    """

    def __init__(self, shape: Shape | None = None) -> None:
        """
        Initialize the equation.

        Parameters
        ----------
        shape
            The shape of the unknowns. If None, defaults to ().
        """
        #: The equation's storage for the unknowns
        self.u: Array = np.zeros(() if shape is None else shape)
        # we keep our own __shape variable, so that the shape is not unintentionally
        # lost when the user changes u. If stored shape is undefined, we'll simply
        # fallback to u.shape
        self.__shape: tuple[int, ...] = self.u.shape
        #: a history of the unknowns, needed e.g. for implicit schemes
        self.u_history: list[Array] = []
        #: Reference to a group of equations that this equation belongs to.
        #: Initialized with the DummyEquationGroup that only contains the current
        #: equation.
        self.group: EquationGroup = DummyEquationGroup(self)
        #: Does the equation couple to any other unknowns?
        #: If it is coupled, then all unknowns and methods of this equation will have
        #: the full dimension of the problem and need to be mapped to the equation's
        #: variables accordingly. Otherwise, they only have the dimension of this
        #: equation.
        self.is_coupled = False
        #: Optional Jacobian sparsity pattern; when set, finite-difference
        #: Jacobians use graph-colored sparse differentiation instead of dense O(N).
        self._jacobian_sparsity: sp.csc_matrix | None = None
        self._jacobian_colors: np.ndarray[Any, np.dtype[np.intp]] | None = None

    @property
    def jacobian_sparsity(self) -> sp.csc_matrix | None:
        """
        Return the optional Jacobian sparsity pattern for colored sparse FD.

        Returns
        -------
        sp.csc_matrix or None
            Sparsity pattern matrix, or None if dense FD should be used.
        """
        return self._jacobian_sparsity

    @jacobian_sparsity.setter
    def jacobian_sparsity(self, sparsity: Matrix | None) -> None:
        """Set the Jacobian sparsity pattern and invalidate cached column colors."""
        if sparsity is None:
            self._jacobian_sparsity = None
            self._jacobian_colors = None
        else:
            S = sp.csc_matrix(sparsity)
            S.eliminate_zeros()
            self._jacobian_sparsity = S
            self._jacobian_colors = None

    @property
    def ndofs(self) -> int:
        """
        Return the total number of unknowns / degrees of freedom of the equation.

        Returns
        -------
        int
            The total number of degrees of freedom.
        """
        return int(np.prod(self.shape))

    @property
    def shape(self) -> tuple[int, ...]:
        """
        Return the shape of the equation's unknowns: self.u.shape.

        Returns
        -------
        tuple[int, ...]
            The shape of the unknowns.
        """
        # if no shape is explicitly assigned, just return u.shape
        if self.__shape is None or len(self.__shape) == 0:
            return self.u.shape
        # else, return the assigned shape
        return self.__shape

    def reshape(self, shape: Shape) -> None:
        """
        Change the shape of the equation / the equation's unknowns.

        Parameters
        ----------
        shape
            The new shape of the unknowns.
        """
        # resize the unknowns
        self.u = np.asarray(np.resize(self.u, shape), dtype=self.u.dtype)
        # update the internal shape variable
        self.__shape = self.u.shape
        # if the equation belongs to a group of equations, redo it's mapping of the
        # unknowns since the number of unknowns changed
        if self.group is not None:
            self.group.map_unknowns()

    def rhs(self, u: Array) -> Array:
        """
        Calculate the right-hand side of the equation 0 = rhs(u).

        Parameters
        ----------
        u
            The vector of unknowns.

        Returns
        -------
        Array
            The result of the right-hand side evaluation.

        Raises
        ------
        NotImplementedError
            If the method is not implemented by the subclass.
        """
        raise NotImplementedError("No right-hand side (rhs) implemented for this equation!")

    @profile
    def jacobian(self, u: Array) -> Matrix:
        """
        Calculate the Jacobian J = d rhs(u) / du for the unknowns u.

        Defaults to automatic calculation using finite differences with optimal
        scaled perturbation sizes. When :attr:`jacobian_sparsity` is set (and
        the equation is uncoupled), uses Curtis-Powell-Reid graph-colored sparse
        finite differences in ``O(num_colors)`` RHS evaluations without
        allocating a dense ``N x N`` matrix.

        Parameters
        ----------
        u
            The vector of unknowns.

        Returns
        -------
        Matrix
            The Jacobian matrix (sparse CSR if ``jacobian_sparsity`` is set,
            dense array otherwise).
        """
        shape = u.shape if self.is_coupled else self.shape

        def f_flat(u_vec: Array) -> Array:
            return self.rhs(u_vec.reshape(shape)).ravel()

        if not self.is_coupled and self._jacobian_sparsity is not None and self._jacobian_sparsity.shape == (u.size, u.size):
            if self._jacobian_colors is None:
                self._jacobian_colors = color_sparsity_pattern(self._jacobian_sparsity)
            return sparse_fd_jacobian(f_flat, u.ravel(), self._jacobian_sparsity, colors=self._jacobian_colors)

        return dense_fd_jacobian(f_flat, u.ravel())

    def mass_matrix(self) -> Matrix:
        """
        Return the mass matrix M.

        The mass matrix determines the linear relation of the rhs to the temporal
        derivatives: M * du/dt = rhs(u).

        Returns
        -------
        Matrix
            The mass matrix.
        """
        # default case: assume the identity matrix I (--> du/dt = rhs(u))
        return sp.eye(self.ndofs)

    def adapt(self) -> tuple[float, float] | None:
        """
        Adapt the equation to the solution (mesh refinement or similar).

        May be overridden for specific types of equations,
        do not forget to adapt Equation.u_history as well!
        """
        return None

    def save(self) -> DataDict:
        """
        Save everything that is relevant for this equation to a dict.

        The Problem class will call this and save the dict to the disk.
        May be overridden for saving more stuff for specific types of equations.

        Returns
        -------
        dict
            A dictionary containing the state of the equation.
        """
        return {"u": self.u}

    def load(self, data: DataDict) -> None:
        """
        Restore unknowns / parameters / etc. from the given dictionary.

        The dictionary was created by Equation.save(). Equation.load() is the
        inverse of Equation.save(). May be overridden for loading more stuff for
        specific types of equations.

        Parameters
        ----------
        data
            The data dictionary to load from.
        """
        self.u = data["u"]

    def plot(self, ax: Axes) -> None:
        """
        Plot the solution into a matplotlib axes object.

        Parameters
        ----------
        ax
            The matplotlib axes to plot into.
        """
        # check if there is spatial coordinates, otherwise generate fake coordinates
        if hasattr(self, "x"):
            x = getattr(self, "x")
        else:
            x = [np.arange(self.shape[-1])]
        # for 1d
        if len(x) == 1:
            ax.set_xlabel("x")
            ax.set_ylabel("solution u(x,t)")
            # deal with the shape of u
            if len(self.shape) == 1:
                ax.plot(x[0], self.u)
            else:
                for n in range(self.shape[0]):
                    ax.plot(x[0], self.u[n])
        # for 2d
        if len(x) == 2:
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            mx, my = np.meshgrid(x[0], x[1])
            u = self.u.reshape((x[0].size, x[1].size))
            ax.pcolormesh(mx, my, u)


class EquationGroup:
    """
    Groups multiple equations into a single new equation (a system of equations).

    All properties and functions are assembled from the subequations.
    EquationGroups may even form hierarchical trees, where one group of equations
    serves as a subequation to another one.
    """

    def __init__(self, equations: list[EquationLike] | None = None, auto_add: bool = True):
        """
        Initialize the EquationGroup.

        Parameters
        ----------
        equations
            A list of equations or equation groups to include.
        auto_add
            Whether to automatically add the given equations.
        """
        #: the list of sub-equations (or even sub-groups-of-equations)
        self.equations: list[EquationLike] = []
        #: The indices of the equation's unknowns to the group's unknowns and vice versa
        self.idx: dict[EquationLike, slice] = {}
        #: optional reference to a parent EquationGroup
        self.group: EquationGroup | None = None
        # optionally add the given equations
        if equations is not None and auto_add:
            for eq in equations:
                self.add_equation(eq)

    @property
    def ndofs(self) -> int:
        """
        Return the number of unknowns / degrees of freedom of the group.

        Returns
        -------
        int
            The total number of degrees of freedom.
        """
        return sum([eq.ndofs for eq in self.equations])

    @property
    def shape(self) -> tuple[int, ...]:
        """
        Return the shape of the unknowns.

        Returns
        -------
        tuple[int, ...]
            The shape of the unknowns vector.
        """
        return (self.ndofs,)

    @property
    def is_coupled(self) -> bool:
        """
        Return whether the group is coupled.

        A group of equations should never couple to other groups.

        Returns
        -------
        bool
            Always False.
        """
        return False

    @property
    def u(self) -> Array:
        """
        Return the unknowns of the system: combined unknowns of the sub-equations.

        Returns
        -------
        Array
            The combined vector of unknowns.
        """
        return np.concatenate([eq.u.ravel() for eq in self.equations])

    @u.setter
    def u(self, u: Array) -> None:
        """
        Set the unknowns.

        Parameters
        ----------
        u
            The vector of unknowns to set.
        """
        for eq in self.equations:
            # extract the equation's unknowns using the mapping and reshape to the
            # equation's shape
            eq.u = u[self.idx[eq]].reshape(eq.shape)

    def add_equation(self, eq: EquationLike) -> None:
        """
        Add an equation to the group.

        Parameters
        ----------
        eq
            The equation or equation group to add.
        """
        # check if eq already in self.equations
        if eq in self.equations:
            raise ValueError("Equation is already part of this group!")
        # check if eq already in other group
        if hasattr(eq, "group") and not isinstance(eq.group, DummyEquationGroup):
            raise ValueError("Equation is already part of another group of equations! Remove equation from other group first!")
        # append to list of equations
        self.equations.append(eq)
        # assign this group as the equation's group
        eq.group = self
        # redo the mapping from equation's to group's unknowns
        self.map_unknowns()

    def remove_equation(self, eq: EquationLike) -> None:
        """
        Remove an equation from the group.

        Parameters
        ----------
        eq
            The equation or equation group to remove.
        """
        # check if eq in self.equations
        if eq not in self.equations:
            raise ValueError("Equation is not part of this group!")
        # remove from the list of equations
        self.equations.remove(eq)
        # remove the equations association with the group
        eq.group = None
        # restore dummy group
        from .equation import DummyEquationGroup

        eq.group = DummyEquationGroup(eq)
        # redo the mapping from equation's to group's unknowns
        self.map_unknowns()

    def map_unknowns(self) -> None:
        """
        Create the mapping from equation unknowns to group unknowns.

        This ensures that group.u[idx[eq]] = eq.u.ravel() where idx is the mapping.
        """
        # counter for the current position in group.u
        i = 0
        # assign index range for each equation according to their dimension
        for eq in self.equations:
            # unknowns / equations indexing
            # NOTE: It is very important for performance that this is a slice,
            #       not a range or anything else. Slices extract coherent parts
            #       of an array, which goes much much faster than extracting values
            #       from positions given by integer indices.
            # indices of the equation's unknowns in EquationGroup.u
            self.idx[eq] = slice(i, i + eq.ndofs)
            # increment counter by the equation's number of degrees of freedom
            i += eq.ndofs
        # if there is a parent group, update its mapping as well
        if self.group:
            self.group.map_unknowns()

    @profile
    def rhs(self, u: Array) -> Array:
        """
        Calculate the right-hand side of the group 0 = rhs(u).

        Parameters
        ----------
        u
            The vector of unknowns.

        Returns
        -------
        Array
            The result of the right-hand side evaluation.
        """
        # if there is only one equation, we can return the rhs directly
        if len(self.equations) == 1:
            eq = self.equations[0]
            shape = u.shape if eq.is_coupled else eq.shape
            return eq.rhs(u.reshape(shape)).ravel()
        # otherwise, we need to assemble the result vector
        res = np.zeros(self.ndofs, dtype=u.dtype)
        # add the contributions of each equation
        for eq in self.equations:
            if eq.is_coupled:
                # coupled equations work on the full set of variables
                res = res + eq.rhs(u)
            else:
                # uncoupled equations simply work on their own variables, so we do the
                # mapping
                idx = self.idx[eq]
                res[idx] = res[idx] + eq.rhs(u[idx].reshape(eq.shape)).ravel()
        # everything assembled, return result
        return res

    @profile
    def jacobian(self, u: Array) -> Matrix:
        """
        Calculate the Jacobian J = d rhs(u) / du for the unknowns u.

        Parameters
        ----------
        u
            The vector of unknowns.

        Returns
        -------
        Matrix
            The Jacobian matrix.
        """
        # if there is only one equation, we can return the matrix directly
        if len(self.equations) == 1:
            eq = self.equations[0]
            shape = u.shape if eq.is_coupled else eq.shape
            return eq.jacobian(u.reshape(shape))
        # otherwise, we need to assemble the matrix
        J = sp.csr_matrix((self.ndofs, self.ndofs), dtype=u.dtype)
        # add the Jacobian of each equation
        J_uncoupled = []
        for eq in self.equations:
            if eq.is_coupled:
                # coupled equations work on the full set of variables
                eq_jac = eq.jacobian(u)
                if not sp.issparse(eq_jac):
                    eq_jac = sp.csr_matrix(eq_jac)
                # simply add to the global Jacobian
                J += eq_jac
                # add dummy matrix to J_uncoupled
                J_uncoupled.append(sp.csr_matrix((eq.ndofs, eq.ndofs)))
            else:
                # uncoupled equations work on their own variables, so we do a mapping
                idx = self.idx[eq]
                eq_jac = eq.jacobian(u[idx].reshape(eq.shape))
                if not sp.issparse(eq_jac):
                    eq_jac = sp.csr_matrix(eq_jac)
                # add to list to later construct the global Jacobian
                J_uncoupled.append(eq_jac)
        # add contributions of uncoupled equations
        J += sp.block_diag(J_uncoupled, format="csr")
        # all entries assembled, return
        return J

    def mass_matrix(self) -> Matrix:
        """
        Return the mass matrix.

        The mass matrix determines the linear relation of the rhs to the temporal
        derivatives: M * du/dt = rhs(u).

        Returns
        -------
        Matrix
            The mass matrix.
        """
        # if there is only one equation, we can return the matrix directly
        if len(self.equations) == 1:
            return self.equations[0].mass_matrix()
        # otherwise, we need to assemble the matrix
        M = sp.csr_matrix((self.ndofs, self.ndofs))
        # add the entries of each equation
        M_uncoupled = []
        for eq in self.equations:
            if eq.is_coupled:
                # coupled equations work on the full set of variables
                M += eq.mass_matrix()
                # add dummy matrix to M_uncoupled
                M_uncoupled.append(sp.csr_matrix((eq.ndofs, eq.ndofs)))
            else:
                # uncoupled equations simply work on their own variables, so we do a
                # mapping
                M_uncoupled.append(eq.mass_matrix())
        # add contributions of uncoupled equations
        M += sp.block_diag(M_uncoupled, format="csr")
        # all entries assembled, return
        return M

    def list_equations(self) -> list[Equation]:
        """
        Return a flattened list of all equations in the group and sub-groups.

        Returns
        -------
        list[Equation]
            The list of equations.
        """
        res = []
        for eq in self.equations:
            if isinstance(eq, EquationGroup):
                # if it is a group of equations, traverse it
                res += eq.list_equations()
            elif isinstance(eq, Equation):
                # if it is an actual equation, add to the result list
                res.append(eq)
        return res

    def __repr__(self) -> str:
        """
        Return a string representation of the EquationGroups in the terminal.

        Returns
        -------
        str
            The string representation.
        """
        res = super().__repr__()
        # prints tree structure of nested equations
        for i, eq in enumerate(self.equations):
            eq_repr = eq.__repr__()
            if i < len(self.equations) - 1:
                res += "\n ├─" + eq_repr.replace("\n", "\n │ ")
            else:
                res += "\n └─" + eq_repr.replace("\n", "\n   ")
        return res


class DummyEquationGroup(EquationGroup):
    """
    A dummy equation group.

    Equations are designed to always belong to a group. When an Equation is created,
    it belongs to their own "dummy" EquationGroup that groups only the equation itself
    and will be be replaced once the equation is added to any other EquationGroup.
    """

    def __init__(self, equation: EquationLike):
        """
        Initialize the DummyEquationGroup.

        Parameters
        ----------
        equation
            The equation to contain.
        """
        # initialize without auto-adding
        super().__init__([equation], auto_add=False)
        # manually add the equation
        self.equations = [equation]
        equation.group = self
        self.map_unknowns()


# common type for Equations/EquationGroups
EquationLike = Equation | EquationGroup
