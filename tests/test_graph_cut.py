from __future__ import annotations

import numpy as np
import pytest
import torch

from surface_reconstruction import (
    DelaunayGraphCut,
    Device,
    GraphCutMesher,
    GraphCutParameters,
    MeshingMethod,
    OrientedPoints,
    PointVisibility,
    PoissonMesher,
    Precision,
    SampleDistanceTrimmer,
    Tetrahedralization,
    TriangleMesh,
)
from surface_reconstruction.delaunay.ray_walkers import (
    MetalRayWalker,
    TensorRayWalker,
)
from surface_reconstruction.delaunay.tetrahedralization import OUTWARD_FACETS
from surface_reconstruction.delaunay.vertex_cones import VertexCones
from surface_reconstruction.delaunay.walk_geometry import WalkGeometry
from surface_reconstruction.mesh import FaceSheets, MeshEdges

from .surfaces import (
    average,
    euler_characteristic,
    is_closed_oriented_manifold,
    largest,
    seen_room,
    seen_sphere,
)

HAS_MPS = torch.backends.mps.is_available()


def test_parameters_validation() -> None:
    with pytest.raises(ValueError, match="sigma"):
        _ = GraphCutParameters(sigma_factor=0.0)
    with pytest.raises(ValueError, match="behind"):
        _ = GraphCutParameters(behind_factor=-1.0)
    with pytest.raises(ValueError, match="quality"):
        _ = GraphCutParameters(quality_weight=-1.0)
    with pytest.raises(ValueError, match="hull"):
        _ = GraphCutParameters(hull_smoothness=-1.0)
    with pytest.raises(ValueError, match="jitter"):
        _ = GraphCutParameters(jitter=0.1)
    with pytest.raises(ValueError, match="neighbor"):
        _ = GraphCutParameters(neighbor_count=0)
    with pytest.raises(ValueError, match="MPS"):
        _ = Precision.DOUBLE.on(torch.device("mps"))


def test_point_visibility_groups_pairs_by_point() -> None:
    centers = np.array([[0.0, 0.0, 5.0], [5.0, 0.0, 0.0]])
    visibility = PointVisibility.from_pairs(
        centers, np.array([2, 0, 2]), np.array([0, 1, 1]), 4
    )
    np.testing.assert_array_equal(visibility.offsets, [0, 1, 1, 3, 3])
    np.testing.assert_array_equal(visibility.view_indices, [1, 0, 1])
    np.testing.assert_array_equal(visibility.point_indices(), [0, 2, 2])
    assert visibility.point_count == 4 and visibility.observation_count == 3
    with pytest.raises(ValueError, match="pairs"):
        _ = PointVisibility.from_pairs(centers, np.array([4]), np.array([0]), 4)
    with pytest.raises(ValueError, match="view indices"):
        _ = PointVisibility.from_pairs(centers, np.array([0]), np.array([2]), 4)
    with pytest.raises(ValueError, match="visibility"):
        points = np.eye(3)
        _ = OrientedPoints(
            points,
            points,
            visibility=PointVisibility.from_pairs(
                centers, np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), 4
            ),
        )


def test_tetrahedralization_is_oriented_and_adjacent() -> None:
    points = np.random.default_rng(0).normal(size=(300, 3))
    tetrahedralization = Tetrahedralization.build(points)
    corners = points[tetrahedralization.tetrahedra]
    edges = corners[:, 1:] - corners[:, :1]
    volumes = np.sum(edges[:, 0] * np.cross(edges[:, 1], edges[:, 2]), axis=1)
    assert np.all(volumes > 0.0)
    # Every corner lies inside the facets that do not contain it.
    planes = tetrahedralization.facet_planes
    heights = np.sum(planes[:, :, :3] * corners, axis=2) - planes[:, :, 3]
    assert largest(heights) < 0.0
    # Neighbors and mirrors point back at each other.
    neighbors, mirrors = tetrahedralization.neighbors, tetrahedralization.mirrors
    tetrahedron, facet = np.nonzero(neighbors >= 0)
    across = neighbors[tetrahedron, facet]
    np.testing.assert_array_equal(
        neighbors[across, mirrors[tetrahedron, facet]], tetrahedron
    )
    # Adjacent hull facets share exactly one edge.
    hull_tetrahedra, hull_facets = tetrahedralization.hull_facets
    hull_corners = np.sort(
        tetrahedralization.tetrahedra[
            hull_tetrahedra[:, None], OUTWARD_FACETS[hull_facets]
        ],
        axis=1,
    )
    pairs = tetrahedralization.hull_adjacency
    assert len(pairs) * 2 == len(hull_tetrahedra) * 3
    first, second = hull_corners[pairs[:, 0]], hull_corners[pairs[:, 1]]
    shared = np.sum(np.equal(first[:, :, None], second[:, None, :]), axis=(1, 2))
    np.testing.assert_array_equal(shared, 2)


def test_sphere_seen_from_outside_is_closed() -> None:
    samples = seen_sphere(3000, 1e-3, seed=0)
    mesh = DelaunayGraphCut(GraphCutParameters(device=Device.CPU)).reconstruct(samples)
    assert is_closed_oriented_manifold(mesh)
    assert euler_characteristic(mesh) == 2
    assert mesh.vertex_count > 0.99 * len(samples)
    centroids = np.mean(mesh.vertices[mesh.faces], axis=1)
    assert average(
        (np.sum(mesh.face_normals * centroids, axis=1) > 0.0).astype(np.float64)
    ) == pytest.approx(1.0)
    assert mesh.surface_area == pytest.approx(4.0 * np.pi, rel=0.01)


def test_room_seen_from_inside_faces_the_cameras() -> None:
    samples = seen_room(6000, seed=0)
    mesh = DelaunayGraphCut(GraphCutParameters(device=Device.CPU)).reconstruct(samples)
    assert is_closed_oriented_manifold(mesh)
    centroids = np.mean(mesh.vertices[mesh.faces], axis=1)
    assert (
        average(
            (np.sum(mesh.face_normals * centroids, axis=1) < 0.0).astype(np.float64)
        )
        > 0.99
    )
    assert mesh.surface_area == pytest.approx(40.0, rel=0.03)


def test_surfaces_that_touch_themselves_are_cut_apart() -> None:
    samples = seen_sphere(6000, 0.03, seed=0)
    colored = OrientedPoints(
        samples.points,
        samples.normals,
        colors=np.full((len(samples), 3), 90, dtype=np.uint8),
        visibility=samples.visibility,
    )
    # Without the quality term, noise leaves many inside regions that touch.
    shared, separated = (
        DelaunayGraphCut(
            GraphCutParameters(
                device=Device.CPU,
                quality_weight=0.0,
                sigma_factor=2.0,
                is_split_at_pinches=is_split,
            )
        ).reconstruct(colored)
        for is_split in (False, True)
    )
    edges = MeshEdges.from_faces(shared.faces, shared.vertex_count)
    assert np.count_nonzero(edges.is_branching) > 10
    assert is_closed_oriented_manifold(separated)
    # Some edges needed a midpoint, which splits two faces in two.
    assert separated.face_count > shared.face_count
    assert separated.surface_area == pytest.approx(shared.surface_area, rel=1e-12)
    assert np.all(
        np.isin(np.unique(shared.vertices[:, 0]), np.unique(separated.vertices[:, 0]))
    )
    assert separated.vertex_colors is not None
    np.testing.assert_array_equal(separated.vertex_colors, 90)


def test_sheets_along_an_edge_get_their_own_vertices() -> None:
    # Two tetrahedra that share the edge from vertex 0 to vertex 1.
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, -1.0, 0.0],
            [1.0, 1.0, 0.0],
            [-1.0, 1.0, 0.0],
            [-1.0, -1.0, 0.0],
        ]
    )
    solids = ((0, 1, 2, 3), (0, 1, 4, 5))
    rows = [
        [solid[corner] for corner in corners]
        for solid in solids
        for corners in ((0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3))
    ]
    faces = np.array(rows, dtype=np.int64)
    partners = np.full((8, 3), -1, dtype=np.int64)
    for first in (0, 4):
        sides = {
            (rows[index][k], rows[index][(k + 1) % 3]): 3 * index + k
            for index in range(first, first + 4)
            for k in range(3)
        }
        for (start, end), side in sides.items():
            partners[side // 3, side % 3] = sides[end, start]
    mesh = FaceSheets(faces, partners).separate(vertices)
    assert mesh.vertex_count == 8 and mesh.face_count == 8
    assert is_closed_oriented_manifold(mesh)
    np.testing.assert_array_equal(mesh.vertices[mesh.faces], vertices[faces])


def test_far_scenes_and_precisions_agree() -> None:
    samples = seen_sphere(2000, 1e-3, seed=3)
    visibility = samples.visibility
    assert visibility is not None
    meshes: list[TriangleMesh] = []
    for shift, precision in [
        (0.0, Precision.SINGLE),
        (1e6, Precision.SINGLE),
        (1e6, Precision.DOUBLE),
    ]:
        moved = OrientedPoints(
            samples.points + shift,
            samples.normals,
            visibility=PointVisibility(
                visibility.camera_centers + shift,
                visibility.offsets,
                visibility.view_indices,
            ),
        )
        parameters = GraphCutParameters(device=Device.CPU, precision=precision)
        meshes.append(DelaunayGraphCut(parameters).reconstruct(moved))
    for mesh in meshes:
        assert is_closed_oriented_manifold(mesh)
        np.testing.assert_array_equal(mesh.faces, meshes[0].faces)


def test_grid_points_do_not_trap_the_walks() -> None:
    axis = np.arange(12.0)
    grid = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(
        -1, 3
    )
    is_surface = np.any(np.equal(grid, 0.0) | np.equal(grid, 11.0), axis=1)
    points = grid[is_surface] / 11.0 - 0.5
    cameras = 3.0 * np.concatenate([np.eye(3), -np.eye(3)]) + 0.1
    rays = cameras[None, :, :] - points[:, None, :]
    outward = np.where(np.equal(np.abs(points), 0.5), np.sign(points), 0.0)
    point_indices, view_indices = np.nonzero(
        np.sum(outward[:, None, :] * rays, axis=2) > 0.0
    )
    samples = OrientedPoints(
        points,
        points,
        visibility=PointVisibility.from_pairs(
            cameras, point_indices, view_indices, len(points)
        ),
    )
    mesh = DelaunayGraphCut(GraphCutParameters(device=Device.CPU)).reconstruct(samples)
    assert is_closed_oriented_manifold(mesh)
    assert mesh.surface_area == pytest.approx(6.0)


def test_repeated_points_keep_their_lines_of_sight() -> None:
    samples = seen_sphere(1000, 1e-3, seed=4)
    visibility = samples.visibility
    assert visibility is not None
    repeated = OrientedPoints(
        np.concatenate([samples.points, samples.points[:100]]),
        np.concatenate([samples.normals, samples.normals[:100]]),
        visibility=PointVisibility.from_pairs(
            visibility.camera_centers,
            np.concatenate(
                [
                    visibility.point_indices(),
                    1000 + visibility.point_indices()[visibility.point_indices() < 100],
                ]
            ),
            np.concatenate(
                [
                    visibility.view_indices,
                    visibility.view_indices[visibility.point_indices() < 100],
                ]
            ),
            1100,
        ),
    )
    tetrahedralization = Tetrahedralization.build(repeated.points)
    # Each point stands for itself or for the copy that the tetrahedralization kept.
    representatives = tetrahedralization.representatives
    np.testing.assert_array_equal(repeated.points[representatives], repeated.points)
    assert np.all(tetrahedralization.is_vertex[representatives])
    mesh = DelaunayGraphCut(
        GraphCutParameters(device=Device.CPU, jitter=0.0)
    ).reconstruct(repeated)
    assert is_closed_oriented_manifold(mesh)
    assert mesh.vertex_count >= 990


def test_samples_without_lines_of_sight_are_refused() -> None:
    samples = seen_sphere(100, 0.0, seed=0)
    visibility = samples.visibility
    assert visibility is not None
    empty = np.zeros(0, dtype=np.int64)
    blind = OrientedPoints(
        samples.points,
        samples.normals,
        visibility=PointVisibility.from_pairs(
            visibility.camera_centers, empty, empty, 100
        ),
    )
    with pytest.raises(ValueError, match="line of sight"):
        _ = DelaunayGraphCut().reconstruct(blind)


def test_samples_without_visibility_are_refused() -> None:
    samples = seen_sphere(100, 0.0, seed=0)
    with pytest.raises(ValueError, match="visibility"):
        _ = DelaunayGraphCut().reconstruct(
            OrientedPoints(samples.points, samples.normals)
        )


@pytest.mark.skipif(not HAS_MPS, reason="needs an MPS device")
def test_metal_walker_matches_the_tensor_walker() -> None:
    samples = seen_sphere(2000, 1e-2, seed=1)
    visibility = samples.visibility
    assert visibility is not None
    tetrahedralization = Tetrahedralization.build(samples.points)
    geometry = WalkGeometry.from_tetrahedralization(
        tetrahedralization, torch.device("mps"), torch.float32
    )
    cones = VertexCones.from_tetrahedralization(tetrahedralization, geometry)
    points = visibility.point_indices()
    directions = torch.tensor(
        visibility.camera_centers[visibility.view_indices] - samples.points[points],
        dtype=torch.float32,
        device="mps",
    )
    vertices = torch.tensor(points, device="mps")
    starts = cones.locate(vertices, directions)
    weights = torch.ones(len(points), device="mps")
    sigmas = torch.full((len(points),), 0.05, device="mps")
    metal = MetalRayWalker().free_space(
        geometry, vertices, starts, directions, weights, sigmas
    )
    tensor = TensorRayWalker().free_space(
        geometry, vertices, starts, directions, weights, sigmas
    )
    for a, b in [
        (metal.incoming, tensor.incoming),
        (metal.cameras, tensor.cameras),
        (metal.beyond_hull, tensor.beyond_hull),
    ]:
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-4)
    # Both walk the very same cells.
    for segments in (directions, -0.01 * directions):
        segment_starts = cones.locate(vertices, segments)
        for a, b in zip(
            MetalRayWalker().end_cells(geometry, vertices, segment_starts, segments),
            TensorRayWalker().end_cells(geometry, vertices, segment_starts, segments),
            strict=True,
        ):
            torch.testing.assert_close(a, b)


def test_meshing_methods() -> None:
    assert isinstance(MeshingMethod.SCREENED_POISSON.build(), PoissonMesher)
    assert isinstance(MeshingMethod.DELAUNAY_GRAPH_CUT.build(), GraphCutMesher)
    samples = seen_sphere(2000, 0.0, seed=2)
    colored = OrientedPoints(
        samples.points,
        samples.normals,
        colors=np.full((len(samples), 3), 200, dtype=np.uint8),
        visibility=samples.visibility,
    )
    for mesher in (
        GraphCutMesher(DelaunayGraphCut(GraphCutParameters(device=Device.CPU))),
        PoissonMesher(trimmer=SampleDistanceTrimmer()),
    ):
        mesh = mesher.mesh(colored)
        assert mesh.vertex_colors is not None
        np.testing.assert_array_equal(mesh.vertex_colors, 200)
        assert mesh.surface_area == pytest.approx(4.0 * np.pi, rel=0.05)
