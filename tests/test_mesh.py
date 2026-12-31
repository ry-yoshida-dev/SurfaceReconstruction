from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from surface_reconstruction import (
    MeshComponents,
    OrientedPoints,
    TriangleMesh,
    UnitCube,
)


def tetrahedron() -> TriangleMesh:
    vertices = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    )
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    return TriangleMesh(vertices, faces)


def test_mesh_validation() -> None:
    with pytest.raises(ValueError, match="index existing"):
        _ = TriangleMesh(np.zeros((3, 3)), np.array([[0, 1, 3]]))
    with pytest.raises(ValueError, match="finite"):
        _ = TriangleMesh(np.full((3, 3), np.nan), np.array([[0, 1, 2]]))
    with pytest.raises(ValueError, match="color"):
        _ = TriangleMesh(
            np.zeros((3, 3)), np.array([[0, 1, 2]]), np.zeros((2, 3), dtype=np.uint8)
        )


def test_areas_and_normals() -> None:
    mesh = tetrahedron()
    assert mesh.surface_area == pytest.approx(1.5 + 0.5 * math.sqrt(3.0))
    centroid = mesh.vertices.mean(axis=0)
    face_centers = mesh.vertices[mesh.faces].mean(axis=1)
    assert np.all(np.sum(mesh.face_normals * (face_centers - centroid), axis=1) > 0.0)
    np.testing.assert_allclose(np.linalg.norm(mesh.vertex_normals, axis=1), 1.0)
    degenerate = TriangleMesh(np.zeros((3, 3)), np.array([[0, 1, 2]]))
    np.testing.assert_array_equal(degenerate.face_normals, 0.0)


def test_submesh_keeps_used_vertices_and_colors() -> None:
    colors = np.arange(12, dtype=np.uint8).reshape(4, 3)
    mesh = TriangleMesh(tetrahedron().vertices, tetrahedron().faces, colors)
    part = mesh.submesh(np.array([True, False, False, False]))
    assert part.vertex_count == 3 and part.face_count == 1
    np.testing.assert_array_equal(
        part.vertices[part.faces], mesh.vertices[mesh.faces[:1]]
    )
    assert part.vertex_colors is not None
    np.testing.assert_array_equal(part.vertex_colors, colors[[0, 1, 2]])
    with pytest.raises(ValueError, match="one entry per face"):
        _ = mesh.submesh(np.array([True]))


def test_write_ply(tmp_path: Path) -> None:
    colors = np.full((4, 3), 7, dtype=np.uint8)
    mesh = TriangleMesh(tetrahedron().vertices, tetrahedron().faces, colors)
    path = tmp_path / "mesh.ply"
    mesh.write_ply(path)
    data = path.read_bytes()
    header, body = data.split(b"end_header\n")
    assert b"element vertex 4" in header and b"element face 4" in header
    assert b"property uchar red" in header
    assert len(body) == 4 * (3 * 8 + 3) + 4 * (1 + 3 * 4)


def test_components() -> None:
    first = tetrahedron()
    second = TriangleMesh(first.vertices + 5.0, first.faces[:2])
    merged = TriangleMesh(
        np.concatenate([first.vertices, second.vertices]),
        np.concatenate([first.faces, second.faces + 4]),
    )
    components = MeshComponents.from_mesh(merged)
    assert components.count == 2
    np.testing.assert_array_equal(np.sort(components.face_counts()), [2, 4])
    assert float(np.sum(components.areas(merged))) == pytest.approx(merged.surface_area)


def test_oriented_points() -> None:
    points = OrientedPoints(
        np.zeros((2, 3)), np.array([[0.0, 0.0, 2.0], [3.0, 0.0, 0.0]])
    )
    np.testing.assert_allclose(points.normals, [[0, 0, 1], [1, 0, 0]])
    np.testing.assert_array_equal(points.point_weights, 1.0)
    with pytest.raises(ValueError, match="nonzero length"):
        _ = OrientedPoints(np.zeros((1, 3)), np.zeros((1, 3)))
    with pytest.raises(ValueError, match="positive"):
        _ = OrientedPoints(np.zeros((1, 3)), np.ones((1, 3)), weights=np.zeros(1))
    with pytest.raises(ValueError, match="shape"):
        _ = OrientedPoints(np.zeros((1, 2)), np.ones((1, 2)))


def test_unit_cube() -> None:
    points = np.array([[0.0, 0.0, 0.0], [2.0, 1.0, 0.5]])
    cube = UnitCube.enclosing(points, 1.25)
    unit = cube.to_unit(points)
    assert cube.size == pytest.approx(2.5)
    np.testing.assert_allclose(unit.mean(axis=0), [0.5, 0.5, 0.5])
    np.testing.assert_allclose(cube.to_world(unit), points)
    assert UnitCube.enclosing(points[:1], 2.0).size == 1.0
    with pytest.raises(ValueError, match="at least one"):
        _ = UnitCube.enclosing(points, 0.5)
