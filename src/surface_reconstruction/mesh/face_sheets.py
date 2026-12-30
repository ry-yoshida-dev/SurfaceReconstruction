from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse
from array_type import BoolArray, Float64Array, Int64Array, UInt8Array
from scipy.sparse.csgraph import connected_components

from .triangle_mesh import TriangleMesh

_BISECTIONS: tuple[tuple[tuple[int, int, int], ...], ...] = (
    ((0, 1, 2),),
    ((0, 3, 2), (3, 1, 2)),
    ((1, 4, 0), (4, 2, 0)),
    ((3, 1, 4), (0, 3, 4), (0, 4, 2)),
    ((2, 5, 1), (5, 0, 1)),
    ((5, 0, 3), (2, 5, 3), (2, 3, 1)),
    ((4, 2, 5), (1, 4, 5), (1, 5, 0)),
    ((0, 3, 5), (3, 1, 4), (5, 4, 2), (3, 4, 5)),
)
"""
Triangles of a face with some of its sides bisected.

Bit k of the index marks side k, from corner k to corner k + 1, whose midpoint is
point 3 + k; the corners are points 0 to 2.
"""


@dataclass(frozen=True, eq=False)
class FaceSheets:
    """
    Faces of a surface that may touch itself, with the sheet that crosses every side.

    Where a surface touches itself, an edge borders more than two faces or a vertex
    has more than one fan of faces around it. The partner of every side tells which
    two of the faces around its edge continue each other in one sheet.

    Parameters
    ----------
    faces : Int64Array
        Vertex indices of every triangle, (F, 3).
    side_partners : Int64Array
        Side that continues the surface across every side, (F, 3), as 3 f + k for
        side k of face f, which joins corners k and k + 1; -1 where the surface ends.
        Partners are mutual and run along the same edge.
    """

    faces: Int64Array
    side_partners: Int64Array

    def separate(
        self, positions: Float64Array, colors: UInt8Array | None = None
    ) -> TriangleMesh:
        """
        Return the faces as a manifold, with the sheets cut apart where they touch.

        A vertex is repeated for each fan of faces around it. When two sheets along
        an edge still share both of its vertices, because each end has one fan that
        passes the edge twice, all but one of them get a midpoint of their own on
        the edge. The surface covers the same positions as before.

        Parameters
        ----------
        positions : Float64Array
            Positions of the vertices that the faces index, (V, 3).
        colors : UInt8Array or None, default None
            RGB colors of the vertices, (V, 3).

        Returns
        -------
        TriangleMesh
            The faces with only the vertices they use, in their order.
        """
        corners = self.faces.reshape(-1)
        # There are at most as many fans as corners; the fans of a vertex sort together.
        stride = max(len(corners), 1)
        unique, separated = np.unique(
            corners * stride + self._fans(), return_inverse=True
        )
        origins = unique // stride
        faces = np.asarray(separated, dtype=np.int64).reshape(-1, 3)
        vertices = positions[origins]
        vertex_colors = None if colors is None else colors[origins]
        is_bisected = self._shared_sides(faces, len(origins))
        if np.any(is_bisected):
            sides = np.flatnonzero(is_bisected)
            partners = self.side_partners.reshape(-1)[sides]
            groups, middle = np.unique(
                np.where(partners >= 0, np.minimum(sides, partners), sides),
                return_inverse=True,
            )
            middles = np.zeros(len(corners), dtype=np.int64)
            middles[sides] = len(origins) + middle
            first = faces.reshape(-1)[groups]
            second = np.roll(faces, -1, axis=1).reshape(-1)[groups]
            faces = self._bisect(
                faces, is_bisected.reshape(-1, 3), middles.reshape(-1, 3)
            )
            vertices = np.concatenate(
                [vertices, 0.5 * (vertices[first] + vertices[second])]
            )
            if vertex_colors is not None:
                sums = vertex_colors[first].astype(np.float64) + vertex_colors[second]
                vertex_colors = np.concatenate(
                    [vertex_colors, np.rint(0.5 * sums).astype(np.uint8)]
                )
        return TriangleMesh(vertices=vertices, faces=faces, vertex_colors=vertex_colors)

    def _fans(self) -> Int64Array:
        """Return the fan of faces of every corner, (3F,), numbered from zero."""
        count = 3 * len(self.faces)
        sides = np.flatnonzero(self.side_partners.reshape(-1) >= 0)
        partners = self.side_partners.reshape(-1)[sides]
        # A side starts at its own corner and ends at the next one of its face.
        starts, ends = sides, sides - sides % 3 + (sides + 1) % 3
        other_starts = partners
        other_ends = partners - partners % 3 + (partners + 1) % 3
        corners = self.faces.reshape(-1)
        is_reversed = np.equal(corners[starts], corners[other_ends])
        rows = np.concatenate([starts, ends])
        columns = np.concatenate(
            [
                np.where(is_reversed, other_ends, other_starts),
                np.where(is_reversed, other_starts, other_ends),
            ]
        )
        graph = scipy.sparse.coo_array(
            (np.ones(len(rows)), (rows, columns)), shape=(count, count)
        )
        _, fans = connected_components(graph, directed=False)
        return np.asarray(fans, dtype=np.int64)

    def _shared_sides(self, faces: Int64Array, vertex_count: int) -> BoolArray:
        """Return the sides, (3F,), on an edge that an earlier sheet already took."""
        sides = np.arange(faces.size, dtype=np.int64)
        partners = self.side_partners.reshape(-1)
        sheets = np.where(partners >= 0, np.minimum(sides, partners), sides)
        first, second = faces.reshape(-1), np.roll(faces, -1, axis=1).reshape(-1)
        keys = np.minimum(first, second) * vertex_count + np.maximum(first, second)
        _, starts, edges = np.unique(keys, return_index=True, return_inverse=True)
        # Sides come in order, so the first side of an edge is in its lowest sheet.
        return np.not_equal(sheets, sheets[starts][edges])

    @staticmethod
    def _bisect(
        faces: Int64Array, is_bisected: BoolArray, middles: Int64Array
    ) -> Int64Array:
        """Split the faces at the middles, (F, 3), of their bisected sides."""
        points = np.concatenate([faces, middles], axis=1)
        patterns = np.sum(is_bisected * np.array([1, 2, 4], dtype=np.int64), axis=1)
        return np.concatenate(
            [
                points[np.equal(patterns, pattern)][:, np.array(triangles)].reshape(
                    -1, 3
                )
                for pattern, triangles in enumerate(_BISECTIONS)
            ]
        )
