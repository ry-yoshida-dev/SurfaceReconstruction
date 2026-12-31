from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..mesh.mesh_components import MeshComponents
from ..mesh.triangle_mesh import TriangleMesh


@dataclass(frozen=True)
class ComponentFilter:
    """
    Removal of the small connected components of a mesh.

    Parameters
    ----------
    min_area_ratio : float, default 0.01
        Smallest area of a kept component, as a fraction of the largest component's.
    min_face_count : int, default 1
        Fewest faces of a kept component.

    Raises
    ------
    ValueError
        If the ratio is outside [0, 1] or the face count is below one.
    """

    min_area_ratio: float = 0.01
    min_face_count: int = 1

    def __post_init__(self) -> None:
        """Validate the settings."""
        if not 0.0 <= self.min_area_ratio <= 1.0:
            raise ValueError("Invalid area ratio: it must lie in [0, 1].")
        if self.min_face_count < 1:
            raise ValueError("Invalid face count: at least one.")

    def filter(self, mesh: TriangleMesh) -> TriangleMesh:
        """
        Remove the components that are too small.

        Parameters
        ----------
        mesh : TriangleMesh
            Mesh to filter.

        Returns
        -------
        TriangleMesh
            The kept components.
        """
        components = MeshComponents.from_mesh(mesh)
        if components.count == 0:
            return mesh
        areas = components.areas(mesh)
        is_kept = (areas >= self.min_area_ratio * float(np.max(areas))) & (
            components.face_counts() >= self.min_face_count
        )
        return mesh.submesh(is_kept[components.face_labels])
