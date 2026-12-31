from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import Float64Array, Int64Array

from ..mesh.mesh_edges import MeshEdges


def _plane_quadrics(
    normals: Float64Array, points: Float64Array, weights: Float64Array
) -> Float64Array:
    """Return weight p p^T for the planes p = (n, -n . x), (P, 16)."""
    planes = np.concatenate(
        [normals, -np.sum(normals * points, axis=1, keepdims=True)], axis=1
    )
    products = weights[:, None, None] * planes[:, :, None] * planes[:, None, :]
    return np.asarray(products, dtype=np.float64).reshape(-1, 16)


@dataclass(frozen=True, eq=False)
class VertexQuadrics:
    """
    Quadric error matrix of every vertex.

    The quadric of a vertex sums, over its faces, the face area times the squared
    distance to the face plane (Garland and Heckbert, 1997). On the boundary, each
    edge adds to its two vertices the plane through it perpendicular to its face,
    weighted by the boundary weight times the squared edge length, which holds the
    boundary in place. The error of a homogeneous point x is x^T Q x.

    Parameters
    ----------
    matrices : Float64Array
        Symmetric positive semidefinite matrices, (V, 4, 4).
    """

    matrices: Float64Array

    @classmethod
    def from_faces(
        cls,
        vertices: Float64Array,
        faces: Int64Array,
        edges: MeshEdges,
        boundary_weight: float,
    ) -> VertexQuadrics:
        """
        Sum the quadrics of the faces and boundary edges around every vertex.

        Parameters
        ----------
        vertices : Float64Array
            Vertex positions, (V, 3).
        faces : Int64Array
            Vertex indices of every triangle, (F, 3).
        edges : MeshEdges
            Edges of the faces.
        boundary_weight : float
            Weight of the boundary planes, nonnegative.

        Returns
        -------
        VertexQuadrics
            The quadrics.
        """
        corners = vertices[faces]
        crosses = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        lengths = np.sqrt(np.sum(crosses**2, axis=1))
        normals = np.divide(
            crosses,
            lengths[:, None],
            out=np.zeros_like(crosses),
            where=lengths[:, None] > 0.0,
        )
        face_quadrics = _plane_quadrics(normals, corners[:, 0], 0.5 * lengths)
        owners = faces.reshape(-1)
        contributions = np.repeat(face_quadrics, 3, axis=0)
        if boundary_weight > 0.0:
            face, side = np.nonzero(
                edges.is_boundary[edges.side_edges(faces, len(vertices))]
            )
            first = faces[face, side]
            second = faces[face, (side + 1) % 3]
            along = vertices[second] - vertices[first]
            perpendicular = np.cross(along, normals[face])
            size = np.sqrt(np.sum(perpendicular**2, axis=1))
            perpendicular = np.divide(
                perpendicular,
                size[:, None],
                out=np.zeros_like(perpendicular),
                where=size[:, None] > 0.0,
            )
            boundary = _plane_quadrics(
                perpendicular,
                vertices[first],
                boundary_weight * np.sum(along**2, axis=1),
            )
            owners = np.concatenate([owners, first, second])
            contributions = np.concatenate([contributions, boundary, boundary])
        count = len(vertices)
        quadrics = np.stack(
            [
                np.bincount(owners, weights=contributions[:, k], minlength=count)
                for k in range(16)
            ],
            axis=1,
        )
        return cls(matrices=quadrics.reshape(count, 4, 4))
