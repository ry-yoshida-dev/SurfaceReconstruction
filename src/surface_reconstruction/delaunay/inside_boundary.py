from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from array_type import BoolArray, Float64Array, Int64Array, UInt8Array

from ..mesh.face_sheets import FaceSheets
from ..mesh.triangle_mesh import TriangleMesh
from .tetrahedralization import OUTWARD_FACETS, Tetrahedralization


@dataclass(frozen=True, eq=False)
class InsideBoundary:
    """
    Facets of a tetrahedralization between its inside and outside cells.

    The cells are the tetrahedra, then the infinite cell beyond every convex hull
    facet. A facet between two infinite cells has no area, so the surface is open
    where one of them is inside and the other outside.

    Parameters
    ----------
    tetrahedralization : Tetrahedralization
        The cells.
    is_outside : BoolArray
        Whether each tetrahedron, then each infinite cell in the order of
        :attr:`Tetrahedralization.hull_facets`, is outside, (T + H,).
    """

    tetrahedralization: Tetrahedralization
    is_outside: BoolArray

    @cached_property
    def _across(self) -> Int64Array:
        """Return the cell across every facet, (T, 4), infinite cells included."""
        across = self.tetrahedralization.neighbors.copy()
        tetrahedra, facets = self.tetrahedralization.hull_facets
        across[tetrahedra, facets] = len(across) + np.arange(len(tetrahedra))
        return across

    @cached_property
    def _facets(self) -> tuple[Int64Array, Int64Array, BoolArray]:
        """
        Return the tetrahedron, facet index, and side of every boundary facet.

        Tetrahedra inside face out; outside ones face in, which counts only towards
        infinite cells, as interior facets are taken from the inside.
        """
        count = self.tetrahedralization.tetrahedron_count
        is_outside = self.is_outside[:count, None]
        across_outside = self.is_outside[self._across]
        out_tetrahedra, out_facets = np.nonzero(~is_outside & across_outside)
        in_tetrahedra, in_facets = np.nonzero(
            is_outside & ~across_outside & (self.tetrahedralization.neighbors < 0)
        )
        is_facing_out = np.zeros(len(out_facets) + len(in_facets), dtype=np.bool_)
        is_facing_out[: len(out_facets)] = True
        return (
            np.concatenate([out_tetrahedra, in_tetrahedra]).astype(np.int64),
            np.concatenate([out_facets, in_facets]).astype(np.int64),
            is_facing_out,
        )

    @cached_property
    def faces(self) -> Int64Array:
        """
        Vertices of every boundary facet, counterclockwise seen from outside, (F, 3).

        Returns
        -------
        Int64Array
            Read-only faces.
        """
        tetrahedra, facets, is_facing_out = self._facets
        outward = self.tetrahedralization.tetrahedra[
            tetrahedra[:, None], OUTWARD_FACETS[facets]
        ]
        faces = np.where(is_facing_out[:, None], outward, outward[:, ::-1])
        faces.setflags(write=False)
        return faces

    def mesh(
        self,
        positions: Float64Array,
        colors: UInt8Array | None,
        is_split_at_pinches: bool,
    ) -> TriangleMesh:
        """
        Return the boundary as a mesh, with only the vertices it uses.

        Parameters
        ----------
        positions : Float64Array
            Positions to give the vertices of the tetrahedralization, (N, 3).
        colors : UInt8Array or None
            Their RGB colors, (N, 3).
        is_split_at_pinches : bool
            Whether to cut the surface apart where it touches itself, between inside
            regions that meet in an edge or a vertex only, so that it is a manifold.

        Returns
        -------
        TriangleMesh
            The boundary, facing outside.
        """
        if is_split_at_pinches:
            sheets = FaceSheets(self.faces, self.side_partners())
            return sheets.separate(positions, colors)
        shared = TriangleMesh(positions, self.faces, colors)
        return shared.submesh(np.ones(shared.face_count, dtype=np.bool_))

    def side_partners(self) -> Int64Array:
        """
        Return the side that bounds the same inside region across every side.

        From each facet, the inside cells around each of its edges are turned
        through until another boundary facet ends them.

        Returns
        -------
        Int64Array
            Partners of the sides of :attr:`faces`, (F, 3), as
            :class:`FaceSheets` takes them; -1 where the surface ends.
        """
        faces = self.faces
        tetrahedra, facets, is_facing_out = self._facets
        tetrahedron_count = self.tetrahedralization.tetrahedron_count
        corners = self.tetrahedralization.tetrahedra
        mirrors = self.tetrahedralization.mirrors
        hull_tetrahedra, hull_facets = self.tetrahedralization.hull_facets
        face_at = np.full((tetrahedron_count, 4), -1, dtype=np.int64)
        face_at[tetrahedra, facets] = np.arange(len(faces))
        partners = np.full(faces.size, -1, dtype=np.int64)
        active = np.arange(faces.size, dtype=np.int64)
        first = faces.reshape(-1)
        second = np.roll(faces, -1, axis=1).reshape(-1)
        # The current inside cell of every side, and the facet it was entered by.
        cells = np.repeat(
            np.where(is_facing_out, tetrahedra, self._across[tetrahedra, facets]), 3
        )
        entries = np.repeat(facets, 3)
        # The inside cells around an edge are each passed once.
        for _ in range(len(self.is_outside)):
            if len(active) == 0:
                break
            is_infinite = cells >= tetrahedron_count
            # Inside infinite cells lead over the hull edge to the next one, and
            # from there back through its hull facet.
            turned = cells.copy()
            turned[is_infinite] = tetrahedron_count + self._next_hull_facets(
                cells[is_infinite] - tetrahedron_count,
                first[active[is_infinite]],
                second[active[is_infinite]],
            )
            is_ended = is_infinite & self.is_outside[turned]
            exit_tetrahedra, exit_facets = cells.copy(), entries.copy()
            beyond = turned[is_infinite] - tetrahedron_count
            exit_tetrahedra[is_infinite] = hull_tetrahedra[beyond]
            exit_facets[is_infinite] = hull_facets[beyond]
            following = exit_tetrahedra.copy()
            following_entries = exit_facets.copy()
            # A tetrahedron is left by its other facet on the edge, the one opposite
            # the corner of the entry facet that is not on the edge.
            is_finite = ~is_infinite
            finite = cells[is_finite]
            around = corners[finite]
            is_third = (
                np.not_equal(around, first[active[is_finite]][:, None])
                & np.not_equal(around, second[active[is_finite]][:, None])
                & np.not_equal(np.arange(4), entries[is_finite][:, None])
            )
            left = np.argmax(is_third, axis=1)
            exit_facets[is_finite] = left
            following[is_finite] = self._across[finite, left]
            following_entries[is_finite] = mirrors[finite, left]
            is_found = ~is_ended & self.is_outside[following]
            found = face_at[exit_tetrahedra[is_found], exit_facets[is_found]]
            partners[active[is_found]] = self._side_on(
                faces[found], found, first[active[is_found]], second[active[is_found]]
            )
            is_turning = ~is_ended & ~is_found
            active = active[is_turning]
            cells = following[is_turning]
            entries = following_entries[is_turning]
        return partners.reshape(-1, 3)

    @staticmethod
    def _side_on(
        faces: Int64Array, indices: Int64Array, first: Int64Array, second: Int64Array
    ) -> Int64Array:
        """Return the side 3 f + k of every face f, (Q,), between two vertices."""
        is_other = np.not_equal(faces, first[:, None]) & np.not_equal(
            faces, second[:, None]
        )
        # The side after the corner that is not on the edge joins the other two.
        return 3 * indices + (np.argmax(is_other, axis=1) + 1) % 3

    def _next_hull_facets(
        self, hull: Int64Array, first: Int64Array, second: Int64Array
    ) -> Int64Array:
        """Return the hull facet across the edge of two vertices of each, (Q,)."""
        vertex_count = len(self.tetrahedralization.points)
        keys, facets = self._hull_sides
        query = np.minimum(first, second) * vertex_count + np.maximum(first, second)
        slots = np.searchsorted(keys, query)
        return np.asarray(
            np.where(np.equal(facets[slots], hull), facets[slots + 1], facets[slots]),
            dtype=np.int64,
        )

    @cached_property
    def _hull_sides(self) -> tuple[Int64Array, Int64Array]:
        """Return the sorted edge keys of the hull facets' sides, and the facets."""
        vertex_count = len(self.tetrahedralization.points)
        tetrahedra, facets = self.tetrahedralization.hull_facets
        hull = self.tetrahedralization.tetrahedra[
            tetrahedra[:, None], OUTWARD_FACETS[facets]
        ]
        following = np.roll(hull, -1, axis=1)
        keys = np.minimum(hull, following) * vertex_count + np.maximum(hull, following)
        order = np.argsort(keys.reshape(-1), kind="stable")
        return keys.reshape(-1)[order], order // 3
