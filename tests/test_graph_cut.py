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
    SampleDistanceTrimmer,
    Tetrahedralization,
)
from surface_reconstruction.delaunay.minimum_cut import MinimumCut
from surface_reconstruction.delaunay.ray_walkers import (
    MetalRayWalker,
    TensorRayWalker,
)
from surface_reconstruction.delaunay.tetrahedralization import OUTWARD_FACETS
from surface_reconstruction.delaunay.vertex_cones import VertexCones
from surface_reconstruction.delaunay.walk_geometry import WalkGeometry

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
    with pytest.raises(ValueError, match="neighbor"):
        _ = GraphCutParameters(neighbor_count=0)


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


def test_minimum_cut_on_a_chain() -> None:
    # source -> 0 -> 1 -> 2 -> sink: the weakest link, 1 -> 2, is cut.
    is_source_side = MinimumCut().source_side(
        3,
        np.array([0, 1]),
        np.array([1, 2]),
        np.array([5.0, 2.0]),
        np.array([10.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 10.0]),
    )
    np.testing.assert_array_equal(is_source_side, [True, True, False])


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
    geometry = WalkGeometry.of(tetrahedralization, torch.device("mps"), torch.float32)
    cones = VertexCones.of(tetrahedralization, geometry)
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
    behind = -0.01 * directions
    behind_starts = cones.locate(vertices, behind)
    for a, b in zip(
        MetalRayWalker().end_cells(geometry, vertices, behind_starts, behind),
        TensorRayWalker().end_cells(geometry, vertices, behind_starts, behind),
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
