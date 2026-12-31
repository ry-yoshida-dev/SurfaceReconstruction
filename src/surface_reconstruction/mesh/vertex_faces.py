from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse
from array_type import Int64Array


@dataclass(frozen=True, eq=False)
class VertexFaces:
    """
    Faces around every vertex, as compressed rows.

    The faces around vertex v are ``faces[offsets[v]:offsets[v + 1]]``, at whose
    corners ``corners[offsets[v]:offsets[v + 1]]`` it sits.

    Parameters
    ----------
    offsets : Int64Array
        Start of each vertex's faces, (V + 1,).
    faces : Int64Array
        Face of every incidence, (3F,).
    corners : Int64Array
        Corner of the vertex in the face of every incidence, (3F,), in {0, 1, 2}.
    """

    offsets: Int64Array
    faces: Int64Array
    corners: Int64Array

    @classmethod
    def from_faces(cls, faces: Int64Array, vertex_count: int) -> VertexFaces:
        """
        Group the corners of faces by vertex.

        Parameters
        ----------
        faces : Int64Array
            Vertex indices of every triangle, (F, 3).
        vertex_count : int
            Number of vertices V, larger than every index.

        Returns
        -------
        VertexFaces
            The incidences, in face order for each vertex.
        """
        corners = faces.reshape(-1)
        count = len(corners)
        # A sparse matrix of the corners by vertex counting-sorts them in O(F + V).
        grouped = scipy.sparse.csr_array(
            (
                np.ones(count, dtype=np.int8),
                (corners, np.arange(count, dtype=np.int64)),
            ),
            shape=(vertex_count, count),
        )
        order = np.asarray(grouped.indices, dtype=np.int64)
        return cls(
            offsets=np.asarray(grouped.indptr, dtype=np.int64),
            faces=(order // 3).astype(np.int64),
            corners=(order % 3).astype(np.int64),
        )

    def around(self, vertices: Int64Array) -> tuple[Int64Array, Int64Array]:
        """
        Return the incidences around some vertices.

        Parameters
        ----------
        vertices : Int64Array
            Vertices, (Q,).

        Returns
        -------
        tuple[Int64Array, Int64Array]
            The query of every incidence, (I,), and the incidence, (I,), into
            :attr:`faces` and :attr:`corners`.
        """
        starts = self.offsets[vertices]
        counts = self.offsets[vertices + 1] - starts
        queries = np.repeat(np.arange(len(vertices), dtype=np.int64), counts)
        within = np.arange(len(queries), dtype=np.int64) - np.repeat(
            np.cumsum(counts) - counts, counts
        )
        return queries, starts[queries] + within
