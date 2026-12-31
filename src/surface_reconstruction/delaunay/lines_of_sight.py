from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import Float64Array, Int64Array

from ..point_visibility import PointVisibility
from .tetrahedralization import Tetrahedralization


@dataclass(frozen=True, eq=False)
class LinesOfSight:
    """
    Lines of sight from the vertices of a tetrahedralization to their cameras.

    Parameters
    ----------
    vertices : Int64Array
        Vertex of every line of sight, (R,).
    directions : Float64Array
        Camera center minus vertex position, (R, 3), nonzero.
    weights : Float64Array
        Weight of every line of sight, (R,), positive.
    spacings : Float64Array
        Spacing of the samples around every vertex, (R,), positive.
    """

    vertices: Int64Array
    directions: Float64Array
    weights: Float64Array
    spacings: Float64Array

    @classmethod
    def from_visibility(
        cls,
        tetrahedralization: Tetrahedralization,
        camera_centers: Float64Array,
        visibility: PointVisibility,
        point_weights: Float64Array,
        point_spacings: Float64Array,
    ) -> LinesOfSight:
        """
        Gather the lines of sight of observed points.

        A point that the tetrahedralization merged into another vertex, as a
        repeated point, gives its lines of sight to that vertex; a camera at its
        vertex gives none.

        Parameters
        ----------
        tetrahedralization : Tetrahedralization
            Tetrahedralization of the points.
        camera_centers : Float64Array
            Camera centers in the frame of the tetrahedralization, (V, 3).
        visibility : PointVisibility
            Cameras that observed each point.
        point_weights : Float64Array
            Weight of each point, (N,), positive.
        point_spacings : Float64Array
            Spacing of the samples around each point, (N,), positive.

        Returns
        -------
        LinesOfSight
            The lines of sight.

        Raises
        ------
        ValueError
            If no line of sight remains.
        """
        observed = visibility.point_indices()
        vertices = tetrahedralization.representatives[observed]
        directions = (
            camera_centers[visibility.view_indices]
            - tetrahedralization.points[vertices]
        )
        is_kept = np.any(np.not_equal(directions, 0.0), axis=1)
        if not np.any(is_kept):
            raise ValueError("Invalid samples: no line of sight is usable.")
        return cls(
            vertices=vertices[is_kept],
            directions=directions[is_kept],
            weights=point_weights[observed[is_kept]],
            spacings=point_spacings[vertices[is_kept]],
        )
