from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import numpy as np
from array_type import Int64Array

type _Vector = tuple[int, int, int]


def _corner(index: int) -> _Vector:
    """Return twice the (x, y, z) offsets of cube corner x + 2y + 4z."""
    return 2 * (index & 1), 2 * ((index >> 1) & 1), 2 * ((index >> 2) & 1)


def _subtract(a: _Vector, b: _Vector) -> _Vector:
    """Return a - b."""
    return a[0] - b[0], a[1] - b[1], a[2] - b[2]


def _cross(a: _Vector, b: _Vector) -> _Vector:
    """Return the cross product a x b."""
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _dot(a: _Vector, b: _Vector) -> int:
    """Return the dot product a . b."""
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _edges() -> list[tuple[int, int]]:
    """
    Return the corners of the twelve cube edges.

    Edge 4a + b runs along axis a from the corner whose other two coordinates are
    the bits of b, in increasing axis order.
    """
    edges: list[tuple[int, int]] = []
    for axis in range(3):
        others = [other for other in range(3) if other != axis]
        for bits in range(4):
            start = ((bits & 1) << others[0]) | (((bits >> 1) & 1) << others[1])
            edges.append((start, start | (1 << axis)))
    return edges


def _faces() -> list[list[int]]:
    """
    Return the corners of the six cube faces, counterclockwise seen from outside.

    Returns
    -------
    list[list[int]]
        Four corner indices per face.
    """
    faces: list[list[int]] = []
    for axis in range(3):
        u, v = (axis + 1) % 3, (axis + 2) % 3
        for side in range(2):
            base = side << axis
            ring = [base, base | (1 << u), base | (1 << u) | (1 << v), base | (1 << v)]
            # The ring turns counterclockwise around +axis; reverse it on the low side.
            faces.append(ring if side == 1 else ring[::-1])
    return faces


@dataclass(frozen=True, eq=False)
class MarchingCubesTable:
    """
    Triangles of the iso-surface in a cube, for each of the 256 sign patterns.

    Corner x + 2y + 4z of a cube is inside when its bit is set in the pattern. The
    surface crosses the edges whose corners differ; on each face its curve cuts the
    inside corners off, and a face with two diagonal inside corners cuts each off
    separately. The rule depends only on the face's own corners, so neighboring
    cubes agree on their shared face and the surface is watertight. The curves close
    into loops, fanned into triangles whose right-hand normals point outside.

    Parameters
    ----------
    edge_corners : Int64Array
        Corners of each edge, (12, 2).
    triangle_offsets : Int64Array
        Start of each pattern's triangles in the triangle list, (257,).
    triangle_edges : Int64Array
        Edges on which the vertices of every triangle lie, (T, 3).
    """

    edge_corners: Int64Array
    triangle_offsets: Int64Array
    triangle_edges: Int64Array

    @classmethod
    @cache
    def build(cls) -> MarchingCubesTable:
        """
        Build the table, once per process.

        Returns
        -------
        MarchingCubesTable
            The table.
        """
        edges = _edges()
        edge_of = {frozenset(pair): index for index, pair in enumerate(edges)}
        # Twice the coordinates, so that edge midpoints are integers too.
        positions = [_corner(index) for index in range(8)]
        midpoints = [
            (
                (positions[a][0] + positions[b][0]) // 2,
                (positions[a][1] + positions[b][1]) // 2,
                (positions[a][2] + positions[b][2]) // 2,
            )
            for a, b in edges
        ]
        faces = _faces()
        offsets = [0]
        triangles: list[tuple[int, int, int]] = []
        for pattern in range(256):
            is_inside = [bool((pattern >> corner) & 1) for corner in range(8)]
            successor: dict[int, int] = {}
            for ring in faces:
                normal = _cross(
                    _subtract(positions[ring[1]], positions[ring[0]]),
                    _subtract(positions[ring[3]], positions[ring[0]]),
                )
                crossings = [
                    position
                    for position in range(4)
                    if is_inside[ring[position]] != is_inside[ring[(position + 1) % 4]]
                ]
                segments: list[tuple[int, int, int]] = []
                if len(crossings) == 2:
                    first, second = crossings
                    inside = next(corner for corner in ring if is_inside[corner])
                    segments.append((first, second, inside))
                elif len(crossings) == 4:
                    # Cut each inside corner off: it lies between the edge before it
                    # and the edge after it along the ring.
                    for position in range(4):
                        if is_inside[ring[position]]:
                            segments.append(
                                ((position + 3) % 4, position, ring[position])
                            )
                for first, second, inside in segments:
                    start = edge_of[frozenset((ring[first], ring[(first + 1) % 4]))]
                    end = edge_of[frozenset((ring[second], ring[(second + 1) % 4]))]
                    direction = _subtract(midpoints[end], midpoints[start])
                    side = _cross(
                        direction, _subtract(positions[inside], midpoints[start])
                    )
                    # Inside lies to the right seen from outside the face.
                    if _dot(side, normal) > 0:
                        start, end = end, start
                    successor[start] = end
            remaining = dict(successor)
            while remaining:
                first = next(iter(remaining))
                loop = [first]
                current = remaining.pop(first)
                while current != first:
                    loop.append(current)
                    current = remaining.pop(current)
                for index in range(1, len(loop) - 1):
                    triangles.append((loop[0], loop[index], loop[index + 1]))
            offsets.append(len(triangles))
        table = cls(
            edge_corners=np.array(edges, dtype=np.int64),
            triangle_offsets=np.array(offsets, dtype=np.int64),
            triangle_edges=np.array(triangles, dtype=np.int64).reshape(-1, 3),
        )
        for array in (table.edge_corners, table.triangle_offsets, table.triangle_edges):
            array.setflags(write=False)
        return table
