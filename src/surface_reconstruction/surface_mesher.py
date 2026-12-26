from __future__ import annotations

from abc import ABC, abstractmethod

from .mesh.triangle_mesh import TriangleMesh
from .oriented_points import OrientedPoints


class SurfaceMesher(ABC):
    """Method that meshes the surface that samples lie on."""

    @abstractmethod
    def mesh(self, samples: OrientedPoints) -> TriangleMesh:
        """
        Mesh the surface of samples.

        Parameters
        ----------
        samples : OrientedPoints
            Samples, with what the method needs of normals and visibility.

        Returns
        -------
        TriangleMesh
            World-space mesh with outward faces, colored when the samples are.
        """
