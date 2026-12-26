from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import Float64Array, Int64Array


@dataclass(frozen=True, eq=False)
class PointVisibility:
    """
    Cameras that observed each point, as compressed rows.

    The views of point p are ``view_indices[offsets[p]:offsets[p + 1]]``; the line of
    sight from each view's camera center to the point crossed only free space.

    Parameters
    ----------
    camera_centers : Float64Array
        World positions of the camera centers, (V, 3).
    offsets : Int64Array
        Start of each point's views, (P + 1,), from zero and nondecreasing.
    view_indices : Int64Array
        Views of all points, (O,), each in [0, V).

    Raises
    ------
    ValueError
        If the shapes disagree, a center is not finite, or an index is out of range.
    """

    camera_centers: Float64Array
    offsets: Int64Array
    view_indices: Int64Array

    def __post_init__(self) -> None:
        """Validate the rows and store read-only copies."""
        centers = np.array(self.camera_centers, dtype=np.float64, copy=True)
        offsets = np.array(self.offsets, dtype=np.int64, copy=True)
        views = np.array(self.view_indices, dtype=np.int64, copy=True)
        if (
            centers.ndim != 2
            or np.size(centers, 1) != 3
            or not np.all(np.isfinite(centers))
        ):
            raise ValueError(
                "Invalid camera centers: finite positions of shape (V, 3)."
            )
        if (
            offsets.ndim != 1
            or len(offsets) == 0
            or offsets[:1].item() != 0
            or np.any(np.diff(offsets) < 0)
            or offsets[-1:].item() != len(views)
        ):
            raise ValueError(
                "Invalid offsets: nondecreasing from zero to the number of views."
            )
        if views.ndim != 1 or np.any(views < 0) or np.any(views >= len(centers)):
            raise ValueError("Invalid view indices: each must name a camera.")
        for array in (centers, offsets, views):
            array.setflags(write=False)
        object.__setattr__(self, "camera_centers", centers)
        object.__setattr__(self, "offsets", offsets)
        object.__setattr__(self, "view_indices", views)

    @classmethod
    def from_pairs(
        cls,
        camera_centers: Float64Array,
        point_indices: Int64Array,
        view_indices: Int64Array,
        point_count: int,
    ) -> PointVisibility:
        """
        Build the rows from observation pairs in any order.

        Parameters
        ----------
        camera_centers : Float64Array
            World positions of the camera centers, (V, 3).
        point_indices : Int64Array
            Point of each observation, (O,), each in [0, point_count).
        view_indices : Int64Array
            View of each observation, (O,).
        point_count : int
            Number of points P.

        Returns
        -------
        PointVisibility
            The observations grouped by point.

        Raises
        ------
        ValueError
            If the pairs disagree in length or a point index is out of range.
        """
        points = np.asarray(point_indices, dtype=np.int64)
        views = np.asarray(view_indices, dtype=np.int64)
        if (
            points.shape != views.shape
            or np.any(points < 0)
            or np.any(points >= point_count)
        ):
            raise ValueError("Invalid pairs: one point in range per view.")
        order = np.argsort(points, kind="stable")
        offsets = np.concatenate(
            [
                np.zeros(1, dtype=np.int64),
                np.cumsum(np.bincount(points, minlength=point_count)),
            ]
        )
        return cls(
            camera_centers=camera_centers, offsets=offsets, view_indices=views[order]
        )

    @property
    def point_count(self) -> int:
        """Return the number of points P."""
        return len(self.offsets) - 1

    @property
    def observation_count(self) -> int:
        """Return the number of observations O."""
        return len(self.view_indices)

    def point_indices(self) -> Int64Array:
        """
        Return the point of every observation, (O,).

        Returns
        -------
        Int64Array
            Point indices, nondecreasing.
        """
        return np.repeat(
            np.arange(self.point_count, dtype=np.int64), np.diff(self.offsets)
        )
