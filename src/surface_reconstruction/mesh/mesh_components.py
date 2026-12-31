from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse
from array_type import Float64Array, Int64Array
from scipy.sparse.csgraph import connected_components

from .triangle_mesh import TriangleMesh


@dataclass(frozen=True, eq=False)
class MeshComponents:
    """
    Connected components of a mesh: faces linked through shared vertices.

    Parameters
    ----------
    face_labels : Int64Array
        Component of every face, (F,), numbered from zero.
    count : int
        Number of components that have faces.
    """

    face_labels: Int64Array
    count: int

    @classmethod
    def from_mesh(cls, mesh: TriangleMesh) -> MeshComponents:
        """
        Label the connected components of a mesh.

        Parameters
        ----------
        mesh : TriangleMesh
            Mesh to label.

        Returns
        -------
        MeshComponents
            Component of every face.
        """
        if mesh.face_count == 0:
            return cls(face_labels=np.zeros(0, dtype=np.int64), count=0)
        rows = mesh.faces.reshape(-1)
        columns = np.roll(mesh.faces, 1, axis=1).reshape(-1)
        graph = scipy.sparse.coo_array(
            (np.ones(len(rows), dtype=np.int8), (rows, columns)),
            shape=(mesh.vertex_count, mesh.vertex_count),
        )
        _, vertex_labels = connected_components(graph, directed=False)
        used, face_labels = np.unique(
            vertex_labels[mesh.faces[:, 0]], return_inverse=True
        )
        return cls(face_labels=face_labels.astype(np.int64), count=len(used))

    def face_counts(self) -> Int64Array:
        """
        Return the number of faces of every component, (count,).

        Returns
        -------
        Int64Array
            Face counts.
        """
        return np.bincount(self.face_labels, minlength=self.count)

    def areas(self, mesh: TriangleMesh) -> Float64Array:
        """
        Return the area of every component, (count,).

        Parameters
        ----------
        mesh : TriangleMesh
            Mesh that was labeled.

        Returns
        -------
        Float64Array
            Areas.
        """
        return np.bincount(
            self.face_labels, weights=mesh.face_areas, minlength=self.count
        )
