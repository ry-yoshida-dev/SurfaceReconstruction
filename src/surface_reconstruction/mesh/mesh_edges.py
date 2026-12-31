from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, Int64Array

_FACE_EDGES = np.array([[0, 1], [1, 2], [2, 0]], dtype=np.int64)
"""Corners of the edge after each corner of a face, in face order."""


def _side_keys(faces: Int64Array, vertex_count: int) -> Int64Array:
    """Return the key, smaller vertex times V plus larger, of every side, (3F,)."""
    sides = faces[:, _FACE_EDGES]
    smaller, larger = np.min(sides, axis=2), np.max(sides, axis=2)
    return (smaller * vertex_count + larger).reshape(-1)


@dataclass(frozen=True, eq=False)
class MeshEdges:
    """
    Unique edges of a triangle mesh, with the faces around them.

    Parameters
    ----------
    edges : Int64Array
        Vertices of every edge, smaller first, (E, 2), sorted.
    face_counts : Int64Array
        Number of faces on every edge, (E,): one on the boundary, two inside a
        manifold, more where the surface branches.
    """

    edges: Int64Array
    face_counts: Int64Array

    @classmethod
    def from_faces(cls, faces: Int64Array, vertex_count: int) -> MeshEdges:
        """
        Find the edges of faces.

        Parameters
        ----------
        faces : Int64Array
            Vertex indices of every triangle, (F, 3).
        vertex_count : int
            Number of vertices V, larger than every index.

        Returns
        -------
        MeshEdges
            The edges.
        """
        keys, counts = np.unique(_side_keys(faces, vertex_count), return_counts=True)
        edges = np.stack([keys // vertex_count, keys % vertex_count], axis=1)
        return cls(edges=edges.astype(np.int64), face_counts=counts.astype(np.int64))

    def side_edges(self, faces: Int64Array, vertex_count: int) -> Int64Array:
        """
        Return the edge of every face side.

        Parameters
        ----------
        faces : Int64Array
            The faces whose edges these are, (F, 3).
        vertex_count : int
            Number of vertices V that the edges were found with.

        Returns
        -------
        Int64Array
            Edge of every side, (F, 3): side k joins corners k and k + 1.
        """
        keys = self.edges[:, 0] * vertex_count + self.edges[:, 1]
        sides = np.searchsorted(keys, _side_keys(faces, vertex_count))
        return sides.reshape(-1, 3).astype(np.int64)

    @property
    def edge_count(self) -> int:
        """Return the number of edges E."""
        return len(self.edges)

    @property
    def is_boundary(self) -> BoolArray:
        """Return whether each edge borders one face only, (E,)."""
        return np.equal(self.face_counts, 1)

    @property
    def is_branching(self) -> BoolArray:
        """Return whether each edge borders more than two faces, (E,)."""
        return np.greater(self.face_counts, 2)

    def vertices_on(self, is_edge: BoolArray, vertex_count: int) -> BoolArray:
        """
        Return whether each vertex lies on one of some edges.

        Parameters
        ----------
        is_edge : BoolArray
            Selected edges, (E,).
        vertex_count : int
            Number of vertices V.

        Returns
        -------
        BoolArray
            Whether each vertex ends a selected edge, (V,).
        """
        is_on = np.zeros(vertex_count, dtype=np.bool_)
        is_on[self.edges[is_edge].ravel()] = True
        return is_on
