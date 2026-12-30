from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import Float64Array, UInt8Array
from scipy.spatial import KDTree

from .mesh.triangle_mesh import TriangleMesh


@dataclass(frozen=True)
class ColorTransferrer:
    """
    Interpolate vertex colors from the colors of the nearest samples.

    Each vertex takes the Gaussian-weighted mean color of its k nearest samples, with
    a multiple of the distance to the nearest of them as the width; a vertex on a
    sample takes its color.

    Parameters
    ----------
    neighbor_count : int, default 8
        Samples that color each vertex.
    width_ratio : float, default 1.0
        Width of the Gaussian over the distance to the nearest sample: larger values
        blend the neighbors more evenly, smaller ones approach the nearest color.

    Raises
    ------
    ValueError
        If the neighbor count is below one or the width ratio is not positive.
    """

    neighbor_count: int = 8
    width_ratio: float = 1.0

    def __post_init__(self) -> None:
        """Validate the settings."""
        if self.neighbor_count < 1:
            raise ValueError("Invalid neighbor count: at least one.")
        if not self.width_ratio > 0.0:
            raise ValueError("Invalid width ratio: it must be positive.")

    def transfer(
        self, mesh: TriangleMesh, points: Float64Array, colors: UInt8Array
    ) -> TriangleMesh:
        """
        Return the mesh colored by the samples.

        Parameters
        ----------
        mesh : TriangleMesh
            Mesh to color.
        points : Float64Array
            Sample positions with shape (P, 3), at least one.
        colors : UInt8Array
            Sample RGB colors with shape (P, 3).

        Returns
        -------
        TriangleMesh
            The same mesh with vertex colors.

        Raises
        ------
        ValueError
            If there are no samples or the colors do not match them.
        """
        if len(points) == 0 or np.shape(colors) != np.shape(points):
            raise ValueError("Invalid samples: at least one, each with an RGB color.")
        count = min(self.neighbor_count, len(points))
        distances, nearest = KDTree(points).query(
            mesh.vertices, k=list(range(1, count + 1)), workers=-1
        )
        distances = np.asarray(distances, dtype=np.float64)
        nearest = np.asarray(nearest, dtype=np.int64)
        closest = distances[:, :1]
        # A vertex on a sample takes that sample's color.
        ratios = np.divide(
            distances,
            closest,
            out=np.where(distances > 0.0, np.inf, 1.0),
            where=closest > 0.0,
        )
        # Relative to the nearest sample's weight, which thus never underflows.
        weights = np.exp(-0.5 * (ratios**2 - 1.0) / self.width_ratio**2)
        weights /= np.sum(weights, axis=1, keepdims=True)
        mixed = np.sum(
            weights[:, :, None] * np.asarray(colors, dtype=np.float64)[nearest], axis=1
        )
        return TriangleMesh(
            vertices=mesh.vertices,
            faces=mesh.faces,
            vertex_colors=np.clip(np.rint(mixed), 0, 255).astype(np.uint8),
        )
