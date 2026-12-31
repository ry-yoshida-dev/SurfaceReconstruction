from __future__ import annotations

import numpy as np
import pytest

from surface_reconstruction import (
    PoissonParameters,
    ScreenedPoisson,
    SurfaceExtractor,
    TriangleMesh,
)
from surface_reconstruction.mesh import MeshEdges, VertexFaces
from surface_reconstruction.simplification import (
    CollapsePlacer,
    CollapseValidator,
    QuadricDecimator,
)
from surface_reconstruction.simplification.independent_collapse_selector import (
    IndependentCollapseSelector,
)

from .surfaces import euler_characteristic, is_closed_oriented_manifold, largest, sphere


def grid(count: int) -> TriangleMesh:
    """Return the square [0, 1]^2 of the plane z = 0 split into 2 count^2 triangles."""
    axis = np.linspace(0.0, 1.0, count + 1)
    x, y = np.meshgrid(axis, axis, indexing="ij")
    vertices = np.stack([x.ravel(), y.ravel(), np.zeros(x.size)], axis=1)
    index = np.arange((count + 1) ** 2).reshape(count + 1, count + 1)
    a, b = index[:-1, :-1].ravel(), index[1:, :-1].ravel()
    c, d = index[1:, 1:].ravel(), index[:-1, 1:].ravel()
    faces = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    return TriangleMesh(vertices, faces)


def test_settings_validation() -> None:
    with pytest.raises(ValueError, match="boundary"):
        _ = QuadricDecimator(boundary_weight=-1.0)
    with pytest.raises(ValueError, match="color weight"):
        _ = QuadricDecimator(color_weight=-1.0)
    with pytest.raises(ValueError, match="fraction"):
        _ = QuadricDecimator(candidate_fraction=0.0)
    with pytest.raises(ValueError, match="tolerance"):
        _ = CollapsePlacer(singular_tolerance=1.0)
    with pytest.raises(ValueError, match="cosine"):
        _ = CollapseValidator(min_normal_cosine=1.0)
    with pytest.raises(ValueError, match="face count"):
        _ = QuadricDecimator().decimate(grid(2), -1)


def test_edges_and_incidences() -> None:
    mesh = grid(3)
    edges = MeshEdges.from_faces(mesh.faces, mesh.vertex_count)
    # A 3 x 3 grid has 24 edges, 12 of them on the boundary.
    assert edges.edge_count == 33 and int(np.sum(edges.is_boundary)) == 12
    sides = edges.side_edges(mesh.faces, mesh.vertex_count)
    np.testing.assert_array_equal(
        np.sort(edges.edges[sides], axis=2),
        np.sort(mesh.faces[:, [[0, 1], [1, 2], [2, 0]]], axis=2),
    )
    incidences = VertexFaces.from_faces(mesh.faces, mesh.vertex_count)
    queries, slots = incidences.around(np.arange(mesh.vertex_count))
    np.testing.assert_array_equal(
        mesh.faces[incidences.faces[slots], incidences.corners[slots]], queries
    )


def test_placement_minimizes_the_quadric() -> None:
    # Three planes through (1, 2, 3) pin the point; one plane leaves it free in-plane.
    normals = np.eye(3)
    point = np.array([1.0, 2.0, 3.0])
    planes = np.concatenate([normals, -normals @ point[:, None]], axis=1)
    quadric = planes.T @ planes
    flat = planes[2:3].T @ planes[2:3]
    positions, errors = CollapsePlacer().place(
        np.stack([quadric, flat]),
        np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
        np.array([[2.0, 0.0, 0.0], [2.0, 2.0, 0.0]]),
    )
    np.testing.assert_allclose(
        positions, [[1.0, 2.0, 3.0], [1.0, 1.0, 3.0]], atol=1e-12
    )
    np.testing.assert_allclose(errors, 0.0, atol=1e-12)


def test_independent_collapses_do_not_touch() -> None:
    mesh = grid(10)
    edges = MeshEdges.from_faces(mesh.faces, mesh.vertex_count)
    ranks = np.random.default_rng(0).permutation(edges.edge_count).astype(np.int64)
    taken = IndependentCollapseSelector().select(edges.edges, ranks, mesh.vertex_count)
    assert np.any(taken)
    # No edge joins two taken edges, nor do they share a vertex.
    owner = np.full(mesh.vertex_count, -1)
    chosen = edges.edges[taken]
    assert len(np.unique(chosen)) == chosen.size
    owner[chosen[:, 0]] = np.arange(len(chosen))
    owner[chosen[:, 1]] = np.arange(len(chosen))
    ends = owner[edges.edges]
    is_joining = np.logical_and(
        np.logical_and(ends[:, 0] >= 0, ends[:, 1] >= 0),
        np.not_equal(ends[:, 0], ends[:, 1]),
    )
    assert not np.any(is_joining)


def test_sphere_stays_closed_and_round() -> None:
    samples = sphere(20000, 1.0, np.zeros(3), seed=0)
    mesh = SurfaceExtractor().extract(
        ScreenedPoisson(PoissonParameters(max_depth=6)).reconstruct(samples)
    )
    for target in (4000, 500):
        simplified = QuadricDecimator().decimate(mesh, target)
        assert target - 2 <= simplified.face_count <= target
        assert is_closed_oriented_manifold(simplified)
        assert euler_characteristic(simplified) == 2
        radii = np.sqrt(np.sum(simplified.vertices**2, axis=1))
        assert largest(np.abs(radii - 1.0)) < 0.03
        assert simplified.surface_area == pytest.approx(mesh.surface_area, rel=0.02)


def test_plane_keeps_its_boundary_and_colors() -> None:
    mesh = grid(20)
    # The ramp rises by 12 per cell, so 8 bits hold it exactly.
    colors = np.rint(240.0 * mesh.vertices[:, :1] * np.ones((1, 3))).astype(np.uint8)
    colored = TriangleMesh(mesh.vertices, mesh.faces, colors)
    simplified = QuadricDecimator().decimate(colored, 50)
    assert simplified.face_count <= 50
    assert simplified.surface_area == pytest.approx(1.0)
    assert largest(np.abs(simplified.vertices[:, 2])) < 1e-12
    edges = MeshEdges.from_faces(simplified.faces, simplified.vertex_count)
    boundary = simplified.vertices[edges.edges[edges.is_boundary].ravel()]
    distance = np.min(
        np.stack(
            [boundary[:, 0], 1 - boundary[:, 0], boundary[:, 1], 1 - boundary[:, 1]]
        ),
        axis=0,
    )
    assert largest(np.abs(distance)) < 1e-9
    assert simplified.vertex_colors is not None
    # Color quadrics reproduce a linear ramp exactly, up to rounding to 8 bits.
    expected = 240.0 * simplified.vertices[:, 0]
    assert largest(np.abs(simplified.vertex_colors[:, 0] - expected)) <= 0.5 + 1e-6


def test_decimation_is_the_same_far_from_the_origin() -> None:
    mesh = grid(30)
    x, y = mesh.vertices[:, 0], mesh.vertices[:, 1]
    vertices = np.stack([x, y, 0.05 * np.sin(6.0 * x) * np.cos(5.0 * y)], axis=1)
    colors = np.where(x[:, None] > 0.5, 255, 0) * np.ones((1, 3), dtype=np.int64)
    shift = np.array([5e5, 4e6, 100.0])
    near, far = (
        QuadricDecimator().decimate(
            TriangleMesh(vertices + offset, mesh.faces, colors.astype(np.uint8)), 200
        )
        for offset in (np.zeros(3), shift)
    )
    np.testing.assert_array_equal(far.faces, near.faces)
    np.testing.assert_allclose(far.vertices - shift, near.vertices, atol=1e-6)


def test_lone_triangles_and_tetrahedra_stay() -> None:
    triangle = np.array([[0, 1, 2]])
    tetrahedron = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    vertices = np.concatenate([np.eye(3), np.zeros((1, 3))])
    for faces in (triangle, tetrahedron):
        simplified = QuadricDecimator().decimate(TriangleMesh(vertices, faces), 0)
        assert simplified.face_count == len(faces)
    # Larger meshes stop there: a closed one stays closed, an open one open.
    samples = sphere(3000, 1.0, np.zeros(3), seed=1)
    closed = SurfaceExtractor().extract(
        ScreenedPoisson(PoissonParameters(max_depth=5)).reconstruct(samples)
    )
    smallest = QuadricDecimator().decimate(closed, 0)
    assert is_closed_oriented_manifold(smallest)
    assert euler_characteristic(smallest) == 2
    assert QuadricDecimator().decimate(grid(6), 0).face_count > 0


def test_faces_with_repeated_corners_do_not_block_collapses() -> None:
    mesh = grid(10)
    edges = MeshEdges.from_faces(mesh.faces, mesh.vertex_count).edges
    degenerate = np.concatenate([edges, edges[:, 1:]], axis=1)
    dirty = TriangleMesh(mesh.vertices, np.concatenate([mesh.faces, degenerate]))
    simplified = QuadricDecimator().decimate(dirty, 20)
    assert simplified.face_count <= 20
    assert simplified.surface_area == pytest.approx(1.0)


def test_color_boundary_survives_decimation() -> None:
    mesh = grid(40)
    is_right = mesh.vertices[:, 0] > 0.5 + 1e-9
    colors = np.where(is_right[:, None], 255, 0).astype(np.uint8) * np.ones(
        (1, 3), dtype=np.uint8
    )
    colored = TriangleMesh(mesh.vertices, mesh.faces, colors)
    with_color = QuadricDecimator().decimate(colored, 200)
    without_color = QuadricDecimator(color_weight=0.0).decimate(colored, 200)

    def mixed_area(simplified: TriangleMesh) -> float:
        """Return the area of the faces whose corners disagree in color."""
        assert simplified.vertex_colors is not None
        red = simplified.vertex_colors[simplified.faces, 0].astype(np.int64)
        is_mixed = np.not_equal(np.min(red, axis=1), np.max(red, axis=1))
        return float(np.sum(simplified.face_areas[is_mixed]))

    assert mixed_area(with_color) < 0.5 * mixed_area(without_color)
