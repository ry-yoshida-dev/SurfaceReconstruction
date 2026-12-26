from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import Float64Array


@dataclass(frozen=True, eq=False)
class UnitCube:
    """
    Similarity that maps a cube of the world onto the unit cube [0, 1]^3.

    Parameters
    ----------
    origin : Float64Array
        World position of the corner (0, 0, 0), (3,).
    size : float
        World edge length of the cube.

    Raises
    ------
    ValueError
        If the origin is not a finite 3-vector or the size is not positive.
    """

    origin: Float64Array
    size: float

    def __post_init__(self) -> None:
        """Validate the cube and store a read-only origin."""
        origin = np.array(self.origin, dtype=np.float64, copy=True)
        if origin.shape != (3,) or not np.all(np.isfinite(origin)):
            raise ValueError("Invalid origin: a finite 3-vector.")
        if not (np.isfinite(self.size) and self.size > 0.0):
            raise ValueError("Invalid size: it must be finite and positive.")
        origin.setflags(write=False)
        object.__setattr__(self, "origin", origin)

    @classmethod
    def enclosing(cls, points: Float64Array, scale: float) -> UnitCube:
        """
        Return the cube centered on the bounding box of points, enlarged by a scale.

        Parameters
        ----------
        points : Float64Array
            World points with shape (P, 3), at least one.
        scale : float
            Ratio of the cube edge to the longest edge of the bounding box, at
            least one.

        Returns
        -------
        UnitCube
            The cube; a cube of unit size around a single point.

        Raises
        ------
        ValueError
            If there are no points or the scale is below one.
        """
        if len(points) == 0:
            raise ValueError("Invalid points: at least one is needed.")
        if not scale >= 1.0:
            raise ValueError("Invalid scale: it must be at least one.")
        lower = np.min(points, axis=0)
        upper = np.max(points, axis=0)
        extent = float(np.max(upper - lower))
        size = scale * extent if extent > 0.0 else 1.0
        return cls(origin=0.5 * (lower + upper) - 0.5 * size, size=size)

    def to_unit(self, points: Float64Array) -> Float64Array:
        """
        Map world points into the cube's coordinates.

        Parameters
        ----------
        points : Float64Array
            World points with shape (..., 3).

        Returns
        -------
        Float64Array
            Coordinates in which the cube is [0, 1]^3.
        """
        return (np.asarray(points, dtype=np.float64) - self.origin) / self.size

    def to_world(self, points: Float64Array) -> Float64Array:
        """
        Map cube coordinates back to the world.

        Parameters
        ----------
        points : Float64Array
            Coordinates with shape (..., 3).

        Returns
        -------
        Float64Array
            World points.
        """
        return np.asarray(points, dtype=np.float64) * self.size + self.origin
