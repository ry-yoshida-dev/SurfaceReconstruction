from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from array_type import BoolArray, Float64Array, Int64Array
from scipy.spatial import Delaunay

OUTWARD_FACETS = np.array([[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]], dtype=np.int64)
"""
Corners of the facet opposite each corner of a positively oriented tetrahedron, in
the order whose right-hand normal points out of the tetrahedron.
"""


@dataclass(frozen=True, eq=False)
class Tetrahedralization:
    """
    Delaunay tetrahedralization of points, with its adjacency.

    Every tetrahedron of positive volume is positively oriented: its fourth corner
    lies on the side of the first three that their counterclockwise order faces.
    Cospherical points, as on grids, can also give flat tetrahedra of zero volume. Facet k of a tetrahedron
    is the one opposite its corner k; the neighbor across it is -1 on the convex hull.

    Parameters
    ----------
    points : Float64Array
        Vertex positions, (N, 3).
    tetrahedra : Int64Array
        Corners of every tetrahedron, (T, 4).
    neighbors : Int64Array
        Tetrahedron across each facet, (T, 4), or -1.
    mirrors : Int64Array
        Index of the same facet in the neighbor across it, (T, 4), or -1.
    representatives : Int64Array
        Vertex that stands for each point, (N,): the point itself, or for a point
        that the tetrahedralization merged into another, as repeated points are,
        the vertex nearest to it.
    """

    points: Float64Array
    tetrahedra: Int64Array
    neighbors: Int64Array
    mirrors: Int64Array
    representatives: Int64Array

    @classmethod
    def build(cls, points: Float64Array) -> Tetrahedralization:
        """
        Tetrahedralize points.

        Parameters
        ----------
        points : Float64Array
            Positions with shape (N, 3), at least four and not coplanar. Repeated
            points become vertices of no tetrahedron. Qhull's tolerances are
            relative to the coordinates, so points far from the origin should be
            centered first.

        Returns
        -------
        Tetrahedralization
            The Delaunay tetrahedralization.
        """
        positions = np.array(points, dtype=np.float64, copy=True)
        delaunay = Delaunay(positions)
        tetrahedra = np.asarray(delaunay.simplices, dtype=np.int64).copy()
        neighbors = np.asarray(delaunay.neighbors, dtype=np.int64).copy()
        corners = positions[tetrahedra]
        volumes = np.sum(
            (corners[:, 1] - corners[:, 0])
            * np.cross(corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 0]),
            axis=1,
        )
        is_negative = volumes < 0.0
        # Swapping two corners, and the facets opposite them, flips the orientation.
        tetrahedra[is_negative] = tetrahedra[is_negative][:, [0, 1, 3, 2]]
        neighbors[is_negative] = neighbors[is_negative][:, [0, 1, 3, 2]]
        count = len(tetrahedra)
        mirrors = np.full((count, 4), -1, dtype=np.int64)
        tetrahedron, facet = np.nonzero(neighbors >= 0)
        across = neighbors[tetrahedron, facet]
        mirrors[tetrahedron, facet] = np.argmax(
            np.equal(neighbors[across], tetrahedron[:, None]), axis=1
        )
        representatives = np.arange(len(positions), dtype=np.int64)
        merged = np.asarray(delaunay.coplanar, dtype=np.int64).reshape(-1, 3)
        representatives[merged[:, 0]] = merged[:, 2]
        for array in (positions, tetrahedra, neighbors, mirrors, representatives):
            array.setflags(write=False)
        return cls(
            points=positions,
            tetrahedra=tetrahedra,
            neighbors=neighbors,
            mirrors=mirrors,
            representatives=representatives,
        )

    @property
    def tetrahedron_count(self) -> int:
        """Return the number of tetrahedra T."""
        return len(self.tetrahedra)

    @cached_property
    def facet_planes(self) -> Float64Array:
        """
        Outward unit normal and offset of every facet, (T, 4, 4).

        A point x lies outside facet k of tetrahedron t when
        ``planes[t, k, :3] @ x > planes[t, k, 3]``; degenerate facets have zero
        normals.

        Returns
        -------
        Float64Array
            Read-only planes.
        """
        corners = self.points[self.tetrahedra[:, OUTWARD_FACETS]]
        normals = np.cross(
            corners[..., 1, :] - corners[..., 0, :],
            corners[..., 2, :] - corners[..., 0, :],
        )
        lengths = np.sqrt(np.sum(normals**2, axis=-1, keepdims=True))
        normals = np.divide(
            normals, lengths, out=np.zeros_like(normals), where=lengths > 0.0
        )
        offsets = np.sum(normals * corners[..., 0, :], axis=-1, keepdims=True)
        planes = np.concatenate([normals, offsets], axis=-1)
        planes.setflags(write=False)
        return planes

    @cached_property
    def hull_facets(self) -> tuple[Int64Array, Int64Array]:
        """
        Convex hull facets: their tetrahedra and facet indices, each (H,).

        Returns
        -------
        tuple[Int64Array, Int64Array]
            Read-only tetrahedra and facets, in row-major order.
        """
        tetrahedra, facets = np.nonzero(self.neighbors < 0)
        tetrahedra, facets = tetrahedra.astype(np.int64), facets.astype(np.int64)
        tetrahedra.setflags(write=False)
        facets.setflags(write=False)
        return tetrahedra, facets

    @cached_property
    def hull_adjacency(self) -> Int64Array:
        """
        Pairs of convex hull facets that share an edge, (3H / 2, 2).

        Facets are indexed in the order of :attr:`hull_facets`; the hull is a closed
        surface, so every hull edge joins exactly two facets.

        Returns
        -------
        Int64Array
            Read-only pairs.
        """
        tetrahedra, facets = self.hull_facets
        corners = self.tetrahedra[tetrahedra[:, None], OUTWARD_FACETS[facets]]
        edges = np.sort(
            np.concatenate(
                [corners[:, [0, 1]], corners[:, [1, 2]], corners[:, [2, 0]]]
            ),
            axis=1,
        )
        owners = np.tile(np.arange(len(tetrahedra), dtype=np.int64), 3)
        order = np.lexsort((edges[:, 1], edges[:, 0]))
        # Sorted, the two facets of every edge are consecutive.
        pairs = owners[order].reshape(-1, 2)
        pairs.setflags(write=False)
        return pairs

    @cached_property
    def circumspheres(self) -> Float64Array:
        """
        Circumcenter and circumradius of every tetrahedron, (T, 4).

        Returns
        -------
        Float64Array
            Read-only centers and radii; infinite for degenerate tetrahedra.
        """
        corners = self.points[self.tetrahedra]
        origin = corners[:, 0]
        edges = corners[:, 1:] - origin[:, None, :]
        squared = np.sum(edges**2, axis=2)
        a, b, c = edges[:, 0], edges[:, 1], edges[:, 2]
        bc, ca, ab = np.cross(b, c), np.cross(c, a), np.cross(a, b)
        determinant = 2.0 * np.sum(a * bc, axis=1, keepdims=True)
        numerator = squared[:, :1] * bc + squared[:, 1:2] * ca + squared[:, 2:3] * ab
        offset = np.divide(
            numerator,
            determinant,
            out=np.full_like(numerator, np.inf),
            where=np.not_equal(determinant, 0.0),
        )
        radius = np.sqrt(np.sum(offset**2, axis=1, keepdims=True))
        spheres = np.concatenate([origin + offset, radius], axis=1)
        spheres.setflags(write=False)
        return spheres

    @cached_property
    def vertex_tetrahedra(self) -> tuple[Int64Array, Int64Array, Int64Array]:
        """
        Tetrahedra around every vertex, as compressed rows.

        Returns
        -------
        tuple[Int64Array, Int64Array, Int64Array]
            Offsets (N + 1,), and the tetrahedron and the corner of the vertex in it
            of every incidence, (4T,) each, grouped by vertex.
        """
        vertices = self.tetrahedra.reshape(-1)
        order = np.argsort(vertices, kind="stable")
        counts = np.bincount(vertices, minlength=len(self.points))
        offsets = np.concatenate([np.zeros(1, dtype=np.int64), np.cumsum(counts)])
        return offsets, order // 4, order % 4

    @property
    def is_vertex(self) -> BoolArray:
        """
        Whether each point is a corner of some tetrahedron, (N,).

        Returns
        -------
        BoolArray
            False for repeated points that the tetrahedralization merged.
        """
        offsets, _, _ = self.vertex_tetrahedra
        return np.diff(offsets) > 0
