from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
from array_type import BoolArray, Float64Array, Int64Array, UInt8Array

from .face_adjacency import FaceAdjacency


@dataclass(frozen=True, eq=False)
class TriangleMesh:
    """
    Indexed triangle mesh with optional vertex colors.

    Faces are oriented counterclockwise seen from outside: the right-hand normal of
    every face points out of the surface.

    Parameters
    ----------
    vertices : Float64Array
        Vertex positions with shape (V, 3).
    faces : Int64Array
        Vertex indices of every triangle with shape (F, 3).
    vertex_colors : UInt8Array or None, default None
        RGB color of every vertex with shape (V, 3).

    Raises
    ------
    ValueError
        If the shapes disagree, a position is not finite, or a face refers to a vertex
        that does not exist.
    """

    vertices: Float64Array
    faces: Int64Array
    vertex_colors: UInt8Array | None = None

    def __post_init__(self) -> None:
        """Validate the arrays and store read-only copies."""
        vertices = np.array(self.vertices, dtype=np.float64, copy=True).reshape(-1, 3)
        faces = np.array(self.faces, dtype=np.int64, copy=True).reshape(-1, 3)
        if not np.all(np.isfinite(vertices)):
            raise ValueError("Invalid mesh: vertex positions must be finite.")
        if np.any(faces < 0) or np.any(faces >= len(vertices)):
            raise ValueError("Invalid mesh: faces must index existing vertices.")
        arrays: list[np.ndarray] = [vertices, faces]
        object.__setattr__(self, "vertices", vertices)
        object.__setattr__(self, "faces", faces)
        if self.vertex_colors is not None:
            colors = np.array(self.vertex_colors, dtype=np.uint8, copy=True)
            if colors.shape != vertices.shape:
                raise ValueError("Invalid mesh: one RGB color per vertex.")
            arrays.append(colors)
            object.__setattr__(self, "vertex_colors", colors)
        for array in arrays:
            array.setflags(write=False)

    @property
    def vertex_count(self) -> int:
        """Return the number of vertices V."""
        return len(self.vertices)

    @property
    def face_count(self) -> int:
        """Return the number of faces F."""
        return len(self.faces)

    @cached_property
    def face_cross_products(self) -> Float64Array:
        """
        Cross product of the two edges of every face, (F, 3).

        Its direction is the face normal and its length twice the face area.

        Returns
        -------
        Float64Array
            Read-only cross products.
        """
        corners = self.vertices[self.faces]
        cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        cross.setflags(write=False)
        return cross

    @cached_property
    def face_centroids(self) -> Float64Array:
        """
        Centroid of every face, (F, 3).

        Returns
        -------
        Float64Array
            Read-only centroids.
        """
        centroids = np.mean(self.vertices[self.faces], axis=1)
        centroids.setflags(write=False)
        return centroids

    @cached_property
    def face_areas(self) -> Float64Array:
        """
        Area of every face, (F,).

        Returns
        -------
        Float64Array
            Read-only areas.
        """
        areas = 0.5 * np.sqrt(np.sum(self.face_cross_products**2, axis=1))
        areas.setflags(write=False)
        return areas

    @cached_property
    def face_normals(self) -> Float64Array:
        """
        Unit normal of every face, (F, 3); zero for degenerate faces.

        Returns
        -------
        Float64Array
            Read-only normals.
        """
        lengths = 2.0 * self.face_areas[:, np.newaxis]
        normals = np.divide(
            self.face_cross_products,
            lengths,
            out=np.zeros((self.face_count, 3), dtype=np.float64),
            where=lengths > 0.0,
        )
        normals.setflags(write=False)
        return normals

    @cached_property
    def face_adjacency(self) -> FaceAdjacency:
        """
        The pairs of faces that share an edge.

        Returns
        -------
        FaceAdjacency
            Adjacency of the faces.
        """
        return FaceAdjacency.from_faces(self.faces, self.vertex_count)

    @cached_property
    def vertex_normals(self) -> Float64Array:
        """
        Area-weighted unit normal of every vertex, (V, 3); zero for isolated vertices.

        Returns
        -------
        Float64Array
            Read-only normals.
        """
        corners = self.faces.reshape(-1)
        crosses = np.repeat(self.face_cross_products, 3, axis=0)
        sums = np.stack(
            [
                np.bincount(corners, crosses[:, axis], minlength=self.vertex_count)
                for axis in range(3)
            ],
            axis=1,
        )
        lengths = np.sqrt(np.sum(sums**2, axis=1, keepdims=True))
        normals = np.divide(sums, lengths, out=np.zeros_like(sums), where=lengths > 0.0)
        normals.setflags(write=False)
        return normals

    @property
    def surface_area(self) -> float:
        """Return the total area of the faces."""
        return float(np.sum(self.face_areas))

    def submesh(self, is_kept: BoolArray) -> TriangleMesh:
        """
        Return the faces that are kept, with only the vertices they use.

        Parameters
        ----------
        is_kept : BoolArray
            Whether each face is kept, (F,).

        Returns
        -------
        TriangleMesh
            The kept faces, renumbered, with their vertices and colors.

        Raises
        ------
        ValueError
            If the mask does not have one entry per face.
        """
        mask = np.asarray(is_kept, dtype=np.bool_)
        if mask.shape != (self.face_count,):
            raise ValueError("Invalid face mask: one entry per face.")
        faces = self.faces[mask]
        is_used = np.zeros(self.vertex_count, dtype=np.bool_)
        is_used[faces.reshape(-1)] = True
        used = np.flatnonzero(is_used)
        renumbering = np.cumsum(is_used, dtype=np.int64) - 1
        colors = None if self.vertex_colors is None else self.vertex_colors[used]
        return TriangleMesh(
            vertices=self.vertices[used],
            faces=renumbering[faces],
            vertex_colors=colors,
        )

    def write_ply(self, path: str | Path) -> None:
        """
        Write the mesh as a binary little-endian PLY file.

        Positions are written as doubles, colors as bytes, and faces as lists of
        three 32-bit indices.

        Parameters
        ----------
        path : str or Path
            File to write.
        """
        fields = [("x", "<f8"), ("y", "<f8"), ("z", "<f8")]
        header = [
            "ply",
            "format binary_little_endian 1.0",
            f"element vertex {self.vertex_count}",
            "property double x",
            "property double y",
            "property double z",
        ]
        if self.vertex_colors is not None:
            fields += [("red", "u1"), ("green", "u1"), ("blue", "u1")]
            header += [
                "property uchar red",
                "property uchar green",
                "property uchar blue",
            ]
        header += [
            f"element face {self.face_count}",
            "property list uchar int vertex_indices",
            "end_header",
        ]
        vertices = np.empty(self.vertex_count, dtype=np.dtype(fields))
        for index, name in enumerate(("x", "y", "z")):
            vertices[name] = self.vertices[:, index]
        if self.vertex_colors is not None:
            for index, name in enumerate(("red", "green", "blue")):
                vertices[name] = self.vertex_colors[:, index]
        faces = np.empty(
            self.face_count, dtype=np.dtype([("count", "u1"), ("indices", "<i4", (3,))])
        )
        faces["count"] = 3
        faces["indices"] = self.faces
        with Path(path).open("wb") as file:
            _ = file.write(("\n".join(header) + "\n").encode("ascii"))
            _ = file.write(vertices.tobytes())
            _ = file.write(faces.tobytes())
