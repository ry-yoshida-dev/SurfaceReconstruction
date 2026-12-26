from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import Float64Array
from scipy.spatial import KDTree

from ..mesh.triangle_mesh import TriangleMesh


@dataclass(frozen=True)
class SampleDistanceTrimmer:
    """
    Removal of the faces that stray from the samples.

    A reconstruction closes holes and open borders with surface that no sample
    supports. A vertex is unsupported when its distance to the nearest sample exceeds
    a ratio of that sample's spacing, the distance to its k-th nearest sample, so the
    rule adapts to the local sampling density. A sample with more than k exact
    duplicates has no spacing of its own and takes the median positive spacing.
    Faces with an unsupported vertex are removed.

    Parameters
    ----------
    max_ratio : float, default 2.0
        Largest distance to the nearest sample, in units of its spacing.
    neighbor_count : int, default 8
        Neighbor k whose distance measures a sample's spacing.

    Raises
    ------
    ValueError
        If the ratio is not positive or the neighbor count is below one.
    """

    max_ratio: float = 2.0
    neighbor_count: int = 8

    def __post_init__(self) -> None:
        """Validate the settings."""
        if not self.max_ratio > 0.0:
            raise ValueError("Invalid ratio: it must be positive.")
        if self.neighbor_count < 1:
            raise ValueError("Invalid neighbor count: at least one.")

    def distance_ratios(self, mesh: TriangleMesh, points: Float64Array) -> Float64Array:
        """
        Return the distance of every vertex to its nearest sample over its spacing.

        Parameters
        ----------
        mesh : TriangleMesh
            Mesh to measure.
        points : Float64Array
            Sample positions with shape (P, 3), more than the neighbor count.

        Returns
        -------
        Float64Array
            Ratios with shape (V,).

        Raises
        ------
        ValueError
            If there are not more samples than the neighbor count.
        """
        if len(points) <= self.neighbor_count:
            raise ValueError("Invalid points: more than the neighbor count are needed.")
        tree = KDTree(points)
        neighbor_distances, _ = tree.query(
            points, k=[self.neighbor_count + 1], workers=-1
        )
        spacings = np.asarray(neighbor_distances, dtype=np.float64).reshape(-1)
        is_spaced = spacings > 0.0
        if np.any(is_spaced) and not np.all(is_spaced):
            spacings = np.where(is_spaced, spacings, np.median(spacings[is_spaced]))
        vertex_distances, nearest = tree.query(mesh.vertices, workers=-1)
        distances = np.asarray(vertex_distances, dtype=np.float64)
        nearest_spacings = spacings[np.asarray(nearest, dtype=np.int64)]
        return np.divide(
            distances,
            nearest_spacings,
            out=np.where(distances > 0.0, np.inf, 0.0),
            where=nearest_spacings > 0.0,
        )

    def trim(self, mesh: TriangleMesh, points: Float64Array) -> TriangleMesh:
        """
        Remove the faces with a vertex that no sample supports.

        Parameters
        ----------
        mesh : TriangleMesh
            Mesh to trim.
        points : Float64Array
            Sample positions with shape (P, 3), more than the neighbor count.

        Returns
        -------
        TriangleMesh
            The supported faces and their vertices.
        """
        is_supported = self.distance_ratios(mesh, points) <= self.max_ratio
        return mesh.submesh(np.all(is_supported[mesh.faces], axis=1))
