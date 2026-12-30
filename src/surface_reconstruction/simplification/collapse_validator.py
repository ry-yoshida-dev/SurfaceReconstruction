from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse
from array_type import BoolArray, Float64Array, Int64Array

from ..mesh.mesh_edges import MeshEdges
from ..mesh.vertex_faces import VertexFaces


def _all(conditions: list[BoolArray]) -> BoolArray:
    """Return where all conditions hold."""
    result = conditions[0]
    for condition in conditions[1:]:
        result = np.logical_and(result, condition)
    return result


@dataclass(frozen=True)
class CollapseValidator:
    """
    Accept the edge collapses that keep the surface a manifold and its faces unfolded.

    Topologically, an edge may collapse when its vertices share no neighbors besides
    the far corners of its faces (the link condition of Dey et al., 1999), when it
    does not join two boundary vertices across the inside, when neither vertex lies on
    an edge where the surface branches, and when it is no edge of a lone triangle or
    tetrahedron, which would vanish or fold flat. Geometrically, every face that moves
    with the collapse must keep a normal within the given angle of its old one and
    must not degenerate.

    Parameters
    ----------
    min_normal_cosine : float, default 0.2
        Smallest cosine between the old and new normal of a moved face; a face
        that folds over, or degenerates, blocks the collapse.

    Raises
    ------
    ValueError
        If the cosine is not in [-1, 1).
    """

    min_normal_cosine: float = 0.2

    def __post_init__(self) -> None:
        """Validate the cosine."""
        if not -1.0 <= self.min_normal_cosine < 1.0:
            raise ValueError("Invalid normal cosine: it must be in [-1, 1).")

    def topological(self, edges: MeshEdges, vertex_count: int) -> BoolArray:
        """
        Return whether each edge may collapse without changing the topology.

        Parameters
        ----------
        edges : MeshEdges
            Edges of the mesh.
        vertex_count : int
            Number of vertices V.

        Returns
        -------
        BoolArray
            Whether each edge may collapse, (E,).
        """
        first, second = edges.edges[:, 0], edges.edges[:, 1]
        ones = np.ones(2 * edges.edge_count, dtype=np.int64)
        adjacency = scipy.sparse.csr_array(
            (
                ones,
                (np.concatenate([first, second]), np.concatenate([second, first])),
            ),
            shape=(vertex_count, vertex_count),
        )
        common = np.asarray(
            adjacency[first].multiply(adjacency[second]).sum(axis=1), dtype=np.int64
        ).reshape(-1)
        is_boundary_vertex = edges.vertices_on(edges.is_boundary, vertex_count)
        is_locked = edges.vertices_on(edges.is_branching, vertex_count)
        is_bridge = _all(
            [~edges.is_boundary, is_boundary_vertex[first], is_boundary_vertex[second]]
        )
        # Neighbors of the vertices. Inside a surface, both ends of an edge have three
        # only on a tetrahedron; on a boundary edge, both have two only on a triangle.
        valences = np.bincount(edges.edges.reshape(-1), minlength=vertex_count)
        smallest = np.where(edges.is_boundary, 2, 3)
        is_smallest = _all(
            [
                np.equal(valences[first], smallest),
                np.equal(valences[second], smallest),
                edges.is_boundary
                | ~(is_boundary_vertex[first] | is_boundary_vertex[second]),
            ]
        )
        return _all(
            [
                ~is_smallest,
                np.equal(common, edges.face_counts),
                ~is_bridge,
                ~is_locked[first],
                ~is_locked[second],
            ]
        )

    def geometric(
        self,
        vertices: Float64Array,
        faces: Int64Array,
        vertex_faces: VertexFaces,
        edges: Int64Array,
        positions: Float64Array,
    ) -> BoolArray:
        """
        Return whether each collapse keeps the faces around it unfolded.

        Parameters
        ----------
        vertices : Float64Array
            Vertex positions, (V, 3).
        faces : Int64Array
            Vertex indices of every triangle, (F, 3).
        vertex_faces : VertexFaces
            Faces around every vertex.
        edges : Int64Array
            Vertices of every edge to check, (C, 2).
        positions : Float64Array
            Position that each edge collapses into, (C, 3).

        Returns
        -------
        BoolArray
            Whether each collapse is valid, (C,).
        """
        count = len(edges)
        ends = np.concatenate([edges[:, 0], edges[:, 1]])
        others = np.concatenate([edges[:, 1], edges[:, 0]])
        queries, incidences = vertex_faces.around(ends)
        triangles = faces[vertex_faces.faces[incidences]]
        # Faces on the edge itself disappear with it.
        is_moved = ~np.any(np.equal(triangles, others[queries][:, None]), axis=1)
        owners = queries[is_moved] % count
        corner = vertex_faces.corners[incidences[is_moved]]
        old = vertices[triangles[is_moved]]
        new = old.copy()
        new[np.arange(len(new)), corner] = positions[owners]
        old_normals = np.cross(old[:, 1] - old[:, 0], old[:, 2] - old[:, 0])
        new_normals = np.cross(new[:, 1] - new[:, 0], new[:, 2] - new[:, 0])
        dots = np.sum(old_normals * new_normals, axis=1)
        old_sizes = np.sqrt(np.sum(old_normals**2, axis=1))
        new_sizes = np.sqrt(np.sum(new_normals**2, axis=1))
        # A face that was degenerate has no normal to keep.
        is_folded = np.logical_or(
            np.equal(new_sizes, 0.0),
            np.logical_and(
                np.greater(old_sizes, 0.0),
                np.less_equal(dots, self.min_normal_cosine * old_sizes * new_sizes),
            ),
        )
        is_valid = np.ones(count, dtype=np.bool_)
        is_valid[owners[is_folded]] = False
        return is_valid
