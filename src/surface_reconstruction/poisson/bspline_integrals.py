from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import Float64Array

from .quadratic_bspline import quadratic_bspline, quadratic_bspline_derivative

BRICK_SIZE = 8
"""Nodes along each axis of a brick of the sparse grids."""

STENCIL_WIDTH = 5
"""Nodes along each axis whose B-splines overlap one B-spline of the same depth."""

_GAUSS_NODES = 0.5 + np.array([-0.5 * np.sqrt(0.6), 0.0, 0.5 * np.sqrt(0.6)])
_GAUSS_WEIGHTS = np.array([5.0, 8.0, 5.0]) / 18.0


@dataclass(frozen=True, eq=False)
class BSplineIntegrals:
    """
    One-dimensional integrals between the quadratic B-splines of one depth over [0, 1].

    Depth d divides [0, 1] into 2^d cells of width h = 2^-d. Node i is centered at
    (i + 1/2) h, and the nodes -1, ..., 2^d are those whose B-splines reach into the
    domain; node i is stored at the shifted index s = i + 1. Integrals stop at the
    domain boundary, which gives the free (Neumann) boundary condition. Row s, column k
    of a table holds the integral between node s and node s + k - 2; rows past the
    last node are zero, so the tables fill whole bricks.

    Parameters
    ----------
    depth : int
        Depth d of the B-splines.

    Raises
    ------
    ValueError
        If the depth is negative.
    """

    depth: int

    def __post_init__(self) -> None:
        """Validate the depth."""
        if self.depth < 0:
            raise ValueError("Invalid depth: it must be nonnegative.")

    @property
    def cell_width(self) -> float:
        """Return the width h = 2^-d of a cell."""
        return 1.0 / (1 << self.depth)

    @property
    def node_count(self) -> int:
        """Return the number of nodes 2^d + 2 along an axis."""
        return (1 << self.depth) + 2

    @property
    def padded_count(self) -> int:
        """Return the node count rounded up to whole bricks."""
        return -(-self.node_count // BRICK_SIZE) * BRICK_SIZE

    def _integrate(
        self, is_first_derivative: bool, is_second_derivative: bool
    ) -> Float64Array:
        """
        Integrate products of node functions over the domain in cell units.

        Parameters
        ----------
        is_first_derivative : bool
            Whether the first factor is the derivative of the B-spline of node s.
        is_second_derivative : bool
            Whether the second factor is the derivative of the B-spline of s + k - 2.

        Returns
        -------
        Float64Array
            Integrals with shape (padded_count, 5), with u = x / h as variable.
        """
        rows = np.arange(self.padded_count, dtype=np.float64)[:, None, None, None]
        offsets = np.arange(STENCIL_WIDTH, dtype=np.float64)[None, :, None, None] - 2.0
        # The B-spline of node s covers the cells s - 2, s - 1, and s in cell units.
        cells = rows + np.arange(-2.0, 1.0)[None, None, :, None]
        u = cells + _GAUSS_NODES[None, None, None, :]
        first = u - (rows - 0.5)
        second = u - (rows + offsets - 0.5)
        f = (
            quadratic_bspline_derivative(first)
            if is_first_derivative
            else quadratic_bspline(first)
        )
        g = (
            quadratic_bspline_derivative(second)
            if is_second_derivative
            else quadratic_bspline(second)
        )
        is_inside = (cells >= 0.0) & (cells < 2.0**self.depth)
        terms = np.where(is_inside, f * g, 0.0) * _GAUSS_WEIGHTS
        is_node = rows[:, :, 0, 0] < self.node_count
        is_neighbor = (rows[:, :, 0, 0] + offsets[:, :, 0, 0] >= 0.0) & (
            rows[:, :, 0, 0] + offsets[:, :, 0, 0] < self.node_count
        )
        return np.where(is_node & is_neighbor, np.sum(terms, axis=(2, 3)), 0.0)

    @property
    def mass(self) -> Float64Array:
        """
        Integrals of products of B-splines, (padded_count, 5).

        Returns
        -------
        Float64Array
            Mass table in world units of length.
        """
        return self.cell_width * self._integrate(False, False)

    @property
    def stiffness(self) -> Float64Array:
        """
        Integrals of products of B-spline derivatives, (padded_count, 5).

        Returns
        -------
        Float64Array
            Stiffness table in inverse world units of length.
        """
        return self._integrate(True, True) / self.cell_width

    @property
    def gradient(self) -> Float64Array:
        """
        Integrals of the derivative of node s times the B-spline of node s + k - 2.

        Returns
        -------
        Float64Array
            Dimensionless table with shape (padded_count, 5).
        """
        return self._integrate(True, False)
