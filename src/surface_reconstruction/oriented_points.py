from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import Float64Array, UInt8Array

from .point_visibility import PointVisibility


@dataclass(frozen=True, eq=False)
class OrientedPoints:
    """
    Points sampled on a surface, with outward normals and optional colors and weights.

    Parameters
    ----------
    points : Float64Array
        Positions with shape (P, 3).
    normals : Float64Array
        Outward normals with shape (P, 3); they are normalized to unit length.
    colors : UInt8Array or None, default None
        RGB colors with shape (P, 3).
    weights : Float64Array or None, default None
        Positive confidences with shape (P,), such as the number of views that agree
        on each point; None weighs every point by one.
    visibility : PointVisibility or None, default None
        Cameras that observed each point, which visibility-based meshing needs.

    Raises
    ------
    ValueError
        If the shapes disagree, a value is not finite, a normal has zero length, a
        weight is not positive, or the visibility is of another number of points.
    """

    points: Float64Array
    normals: Float64Array
    colors: UInt8Array | None = None
    weights: Float64Array | None = None
    visibility: PointVisibility | None = None

    def __post_init__(self) -> None:
        """Validate the arrays and store normalized read-only copies."""
        points = np.array(self.points, dtype=np.float64, copy=True)
        normals = np.array(self.normals, dtype=np.float64, copy=True)
        if points.ndim != 2 or np.size(points, 1) != 3 or normals.shape != points.shape:
            raise ValueError("Invalid points: positions and normals of shape (P, 3).")
        if not (np.all(np.isfinite(points)) and np.all(np.isfinite(normals))):
            raise ValueError("Invalid points: positions and normals must be finite.")
        lengths = np.sqrt(np.sum(normals**2, axis=1, keepdims=True))
        if np.any(np.equal(lengths, 0.0)):
            raise ValueError("Invalid points: every normal needs a nonzero length.")
        normals /= lengths
        arrays: list[np.ndarray] = [points, normals]
        object.__setattr__(self, "points", points)
        object.__setattr__(self, "normals", normals)
        if self.colors is not None:
            colors = np.array(self.colors, dtype=np.uint8, copy=True)
            if colors.shape != points.shape:
                raise ValueError("Invalid points: one RGB color per point.")
            arrays.append(colors)
            object.__setattr__(self, "colors", colors)
        if self.weights is not None:
            weights = np.array(self.weights, dtype=np.float64, copy=True)
            if weights.shape != (len(points),):
                raise ValueError("Invalid points: one weight per point.")
            if not np.all(np.isfinite(weights) & (weights > 0.0)):
                raise ValueError("Invalid points: weights must be finite and positive.")
            arrays.append(weights)
            object.__setattr__(self, "weights", weights)
        if self.visibility is not None and self.visibility.point_count != len(points):
            raise ValueError("Invalid points: the visibility must cover every point.")
        for array in arrays:
            array.setflags(write=False)

    def __len__(self) -> int:
        """Return the number of points P."""
        return len(self.points)

    @property
    def point_weights(self) -> Float64Array:
        """
        Weight of every point with shape (P,): the given weights, or ones.

        Returns
        -------
        Float64Array
            Positive weights.
        """
        if self.weights is None:
            return np.ones(len(self), dtype=np.float64)
        return self.weights
