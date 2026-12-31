from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from array_type import BoolArray, Float64Array, Int64Array

from ..mesh.mesh_edges import MeshEdges
from ..mesh.triangle_mesh import TriangleMesh
from ..mesh.vertex_faces import VertexFaces
from .collapse_placer import CollapsePlacer
from .collapse_validator import CollapseValidator
from .color_quadrics import ColorQuadrics
from .independent_collapse_selector import IndependentCollapseSelector
from .vertex_quadrics import VertexQuadrics


def _all(conditions: list[BoolArray]) -> BoolArray:
    """Return where all conditions hold."""
    result = conditions[0]
    for condition in conditions[1:]:
        result = np.logical_and(result, condition)
    return result


@dataclass(frozen=True)
class QuadricDecimator:
    """
    Mesh simplification by quadric error edge collapses (Garland and Heckbert, 1997).

    Every round prices each edge by the quadric error of collapsing it into its
    best position, takes the cheapest fraction of the valid ones, and collapses
    together those whose neighborhoods do not overlap, each the cheapest around it;
    the surviving vertex sums the quadrics of both. So the order of collapses follows
    their errors as in the sequential algorithm, while each round is a handful of
    array operations. Vertex colors enter the error as quadrics of their own
    (Hoppe, 1999), so collapses respect color boundaries, and the new vertex takes
    the colors that the faces around the edge had at its position.

    Parameters
    ----------
    boundary_weight : float, default 1.0
        Weight of the planes that hold the boundary in place, relative to the face
        planes; zero lets the boundary shrink.
    candidate_fraction : float, default 0.25
        Fraction of the edges, cheapest first, that may collapse in one round;
        smaller fractions follow the error order more closely in more rounds.
    color_weight : float, default 1.0
        Weight of the color error: a difference over the full color range costs as
        much as a distance of this many mean edge lengths of the input. Zero places
        vertices by geometry alone; colors still follow the faces.
    placer : CollapsePlacer, default CollapsePlacer()
        Position that each edge collapses into.
    validator : CollapseValidator, default CollapseValidator()
        Collapses that are allowed.

    Raises
    ------
    ValueError
        If a value is out of range.
    """

    boundary_weight: float = 1.0
    candidate_fraction: float = 0.25
    color_weight: float = 1.0
    placer: CollapsePlacer = field(default_factory=CollapsePlacer)
    validator: CollapseValidator = field(default_factory=CollapseValidator)

    def __post_init__(self) -> None:
        """Validate the settings."""
        if not self.boundary_weight >= 0.0:
            raise ValueError("Invalid boundary weight: it must be nonnegative.")
        if not 0.0 < self.candidate_fraction <= 1.0:
            raise ValueError("Invalid candidate fraction: it must be in (0, 1].")
        if not self.color_weight >= 0.0:
            raise ValueError("Invalid color weight: it must be nonnegative.")

    def decimate(self, mesh: TriangleMesh, face_count: int) -> TriangleMesh:
        """
        Collapse edges until at most a number of faces remain, or none may collapse.

        Parameters
        ----------
        mesh : TriangleMesh
            Mesh to simplify.
        face_count : int
            Number of faces to reach, nonnegative.

        Returns
        -------
        TriangleMesh
            The simplified mesh, with only the vertices it uses.

        Raises
        ------
        ValueError
            If the face count is negative.
        """
        if face_count < 0:
            raise ValueError("Invalid face count: it must be nonnegative.")
        if mesh.face_count <= face_count:
            return mesh.submesh(np.ones(mesh.face_count, dtype=np.bool_))
        # Quadrics hold squared coordinates, whose rounding would drown the errors far
        # from the origin.
        origin = 0.5 * (np.min(mesh.vertices, axis=0) + np.max(mesh.vertices, axis=0))
        vertices = mesh.vertices - origin
        is_moved = np.zeros(mesh.vertex_count, dtype=np.bool_)
        faces = self._proper(mesh.faces)
        count = len(vertices)
        initial_edges = MeshEdges.from_faces(faces, count)
        quadrics = VertexQuadrics.from_faces(
            vertices, faces, initial_edges, self.boundary_weight
        ).matrices
        colors: Float64Array | None = None
        color_quadrics: ColorQuadrics | None = None
        color_scale = 0.0
        if mesh.vertex_colors is not None:
            colors = mesh.vertex_colors.astype(np.float64) / 255.0
            color_quadrics = ColorQuadrics.from_colors(vertices, faces, colors)
            spans = (
                vertices[initial_edges.edges[:, 1]]
                - vertices[initial_edges.edges[:, 0]]
            )
            lengths = np.sqrt(np.sum(spans**2, axis=1))
            mean_length = float(np.mean(lengths)) if len(lengths) > 0 else 0.0
            color_scale = (self.color_weight * mean_length) ** 2
        # Prices of the last round, by edge key, and the vertices changed since.
        priced_keys = np.zeros(0, dtype=np.int64)
        priced_positions = np.zeros((0, 3), dtype=np.float64)
        priced_errors = np.zeros(0, dtype=np.float64)
        is_changed = np.ones(count, dtype=np.bool_)
        while len(faces) > face_count:
            edges = MeshEdges.from_faces(faces, count)
            first, second = edges.edges[:, 0], edges.edges[:, 1]
            keys = first * count + second
            slots = np.minimum(
                np.searchsorted(priced_keys, keys), max(len(priced_keys) - 1, 0)
            )
            is_priced = np.zeros(len(keys), dtype=np.bool_)
            if len(priced_keys) > 0:
                is_priced = np.equal(priced_keys[slots], keys)
            is_stale = ~is_priced | is_changed[first] | is_changed[second]
            positions = np.empty((len(keys), 3), dtype=np.float64)
            errors = np.empty(len(keys), dtype=np.float64)
            positions[~is_stale] = priced_positions[slots[~is_stale]]
            errors[~is_stale] = priced_errors[slots[~is_stale]]
            stale_first, stale_second = first[is_stale], second[is_stale]
            stale_quadrics = quadrics[stale_first] + quadrics[stale_second]
            if color_quadrics is not None and color_scale > 0.0:
                stale_quadrics = stale_quadrics + color_scale * color_quadrics.reduced(
                    stale_first, stale_second
                )
            positions[is_stale], errors[is_stale] = self.placer.place(
                stale_quadrics,
                vertices[stale_first],
                vertices[stale_second],
            )
            priced_keys, priced_positions, priced_errors = keys, positions, errors
            candidates = np.flatnonzero(self.validator.topological(edges, count))
            limit = math.ceil(self.candidate_fraction * edges.edge_count)
            if len(candidates) > limit:
                candidates = candidates[
                    np.argpartition(errors[candidates], limit - 1)[:limit]
                ]
            candidates = candidates[np.argsort(errors[candidates], kind="stable")]
            ranks = np.full(edges.edge_count, edges.edge_count, dtype=np.int64)
            ranks[candidates] = np.arange(len(candidates), dtype=np.int64)
            taken = self._taken(vertices, faces, edges, positions, ranks)
            if len(taken) == 0:
                break
            # Each collapse inside removes two faces.
            needed = (len(faces) - face_count + 1) // 2
            taken = taken[np.argsort(ranks[taken], kind="stable")][:needed]
            kept, removed = first[taken], second[taken]
            if colors is not None and color_quadrics is not None:
                fitted, is_covered = color_quadrics.colors(
                    kept, removed, positions[taken]
                )
                averaged = 0.5 * (colors[kept] + colors[removed])
                colors[kept] = np.where(is_covered[:, None], fitted, averaged)
                color_quadrics.merge(kept, removed)
            vertices[kept] = positions[taken]
            is_moved[kept] = True
            quadrics[kept] += quadrics[removed]
            is_changed = np.zeros(count, dtype=np.bool_)
            is_changed[kept] = True
            survivors = np.arange(count, dtype=np.int64)
            survivors[removed] = kept
            faces = self._proper(survivors[faces])
        result = TriangleMesh(
            vertices=np.where(is_moved[:, None], vertices + origin, mesh.vertices),
            faces=faces,
            vertex_colors=None
            if colors is None
            else np.rint(255.0 * np.clip(colors, 0.0, 1.0)).astype(np.uint8),
        )
        return result.submesh(np.ones(result.face_count, dtype=np.bool_))

    @staticmethod
    def _proper(faces: Int64Array) -> Int64Array:
        """Return the faces whose three corners are distinct vertices."""
        return faces[
            _all(
                [
                    np.not_equal(faces[:, 0], faces[:, 1]),
                    np.not_equal(faces[:, 1], faces[:, 2]),
                    np.not_equal(faces[:, 2], faces[:, 0]),
                ]
            )
        ]

    def _taken(
        self,
        vertices: Float64Array,
        faces: Int64Array,
        edges: MeshEdges,
        positions: Float64Array,
        ranks: Int64Array,
    ) -> Int64Array:
        """
        Return the independent collapses of one round, all geometrically valid.

        The geometric check runs on the selected edges only; an edge that fails it
        leaves the candidates, and the selection is repeated around it.
        """
        count = len(vertices)
        vertex_faces = VertexFaces.from_faces(faces, count)
        is_checked = np.zeros(edges.edge_count, dtype=np.bool_)
        while True:
            taken = np.flatnonzero(
                IndependentCollapseSelector().select(edges.edges, ranks, count)
            )
            unchecked = taken[~is_checked[taken]]
            if len(unchecked) == 0:
                return taken
            is_valid = self.validator.geometric(
                vertices,
                faces,
                vertex_faces,
                edges.edges[unchecked],
                positions[unchecked],
            )
            is_checked[unchecked] = True
            if np.all(is_valid):
                return taken
            ranks[unchecked[~is_valid]] = edges.edge_count
