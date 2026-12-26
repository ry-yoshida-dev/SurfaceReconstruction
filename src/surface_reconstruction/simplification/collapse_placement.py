from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import Float64Array


def _apply(matrices: Float64Array, vectors: Float64Array) -> Float64Array:
    """Return the product of every matrix with its vector, (E, 3)."""
    return np.sum(matrices * vectors[:, None, :], axis=2)


@dataclass(frozen=True)
class CollapsePlacement:
    """
    Position of the vertex that an edge collapses into, minimizing its quadric error.

    The minimizer solves A v = -b for the quadric [[A, b], [b^T, c]]. Where A is
    singular or nearly so, as on flat or straight stretches of surface, the solve
    keeps only the directions whose eigenvalues exceed the tolerance times the
    largest, from the edge midpoint (Lindstrom, 2000): the vertex moves only where
    the quadric pins it, and stays near the edge elsewhere.

    Parameters
    ----------
    singular_tolerance : float, default 1e-3
        Eigenvalue below which, relative to the largest, a direction is left free.

    Raises
    ------
    ValueError
        If the tolerance is not in (0, 1).
    """

    singular_tolerance: float = 1e-3

    def __post_init__(self) -> None:
        """Validate the tolerance."""
        if not 0.0 < self.singular_tolerance < 1.0:
            raise ValueError("Invalid singular tolerance: it must be in (0, 1).")

    def place(
        self, quadrics: Float64Array, first: Float64Array, second: Float64Array
    ) -> tuple[Float64Array, Float64Array]:
        """
        Return the positions and quadric errors of edge collapses.

        Parameters
        ----------
        quadrics : Float64Array
            Summed quadric of the two vertices of every edge, (E, 4, 4).
        first : Float64Array
            Position of the first vertex of every edge, (E, 3).
        second : Float64Array
            Position of the second vertex of every edge, (E, 3).

        Returns
        -------
        tuple[Float64Array, Float64Array]
            Positions, (E, 3), and their errors, (E,), nonnegative.
        """
        a = quadrics[:, :3, :3]
        b = quadrics[:, :3, 3]
        c = quadrics[:, 3, 3]
        midpoints = 0.5 * (first + second)
        eigenvalues, eigenvectors = np.linalg.eigh(a)
        largest = eigenvalues[:, 2:3]
        is_pinned = eigenvalues > self.singular_tolerance * largest
        inverses = np.divide(
            1.0, eigenvalues, out=np.zeros_like(eigenvalues), where=is_pinned
        )
        residuals = -b - _apply(a, midpoints)
        # The truncated inverse U diag(1 / lambda) U^T applied to the residuals.
        coordinates = _apply(np.swapaxes(eigenvectors, 1, 2), residuals)
        positions = midpoints + _apply(eigenvectors, inverses * coordinates)
        errors = (
            np.sum(positions * _apply(a, positions), axis=1)
            + 2.0 * np.sum(b * positions, axis=1)
            + c
        )
        return positions, np.maximum(errors, 0.0)
