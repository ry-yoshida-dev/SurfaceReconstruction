from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import Int64Array

from .mesh_edges import MeshEdges


@dataclass(frozen=True, eq=False)
class FaceAdjacency:
    """
    The pairs of faces that share an edge.

    Around an edge with more than two faces, the faces pair up in a chain, in the
    order of their indices, so the pairs still connect all of them.

    Parameters
    ----------
    pairs : Int64Array
        Faces of every pair, (A, 2), the lower index first.
    """

    pairs: Int64Array

    @classmethod
    def from_faces(cls, faces: Int64Array, vertex_count: int) -> FaceAdjacency:
        """
        Pair the faces around every edge.

        Parameters
        ----------
        faces : Int64Array
            Vertex indices of every triangle, (F, 3).
        vertex_count : int
            Number of vertices V, larger than every index.

        Returns
        -------
        FaceAdjacency
            The pairs.
        """
        edges = MeshEdges.from_faces(faces, vertex_count)
        sides = edges.side_edges(faces, vertex_count).reshape(-1)
        owners = np.repeat(np.arange(len(faces), dtype=np.int64), 3)
        order = np.lexsort((owners, sides))
        sides, owners = sides[order], owners[order]
        is_shared = np.equal(sides[1:], sides[:-1])
        pairs = np.stack([owners[:-1][is_shared], owners[1:][is_shared]], axis=1)
        return cls(pairs=pairs.reshape(-1, 2))

    @property
    def pair_count(self) -> int:
        """Return the number of pairs A."""
        return len(self.pairs)
