from __future__ import annotations

import numpy as np
import pytest

from surface_reconstruction import (
    ColorTransferrer,
    ComponentFilter,
    Device,
    PoissonParameters,
    SampleDistanceTrimmer,
    ScreenedPoisson,
    SurfaceExtractor,
    TriangleMesh,
)

from .surfaces import average, largest, square


def grid(count: int, offset: float) -> TriangleMesh:
    """Return a unit square of the plane z = 0 split into 2 count^2 triangles."""
    axis = np.linspace(0.0, 1.0, count + 1)
    x, y = np.meshgrid(axis, axis, indexing="ij")
    vertices = np.stack([x.ravel() + offset, y.ravel(), np.zeros(x.size)], axis=1)
    index = np.arange((count + 1) ** 2).reshape(count + 1, count + 1)
    a, b = index[:-1, :-1].ravel(), index[1:, :-1].ravel()
    c, d = index[1:, 1:].ravel(), index[:-1, 1:].ravel()
    faces = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    return TriangleMesh(vertices, faces)


def test_trimmer_removes_faces_away_from_samples() -> None:
    mesh = grid(20, 0.0)
    rng = np.random.default_rng(0)
    points = np.concatenate(
        [
            rng.uniform(0.0, 0.5, size=(2000, 1)),
            rng.uniform(0.0, 1.0, size=(2000, 1)),
            np.zeros((2000, 1)),
        ],
        axis=1,
    )
    trimmer = SampleDistanceTrimmer(max_ratio=2.0, neighbor_count=8)
    ratios = trimmer.distance_ratios(mesh, points)
    assert ratios.shape == (mesh.vertex_count,)
    trimmed = trimmer.trim(mesh, points)
    assert largest(trimmed.vertices[:, 0]) < 0.6
    assert trimmed.surface_area == pytest.approx(0.5, abs=0.06)
    with pytest.raises(ValueError, match="more than the neighbor count"):
        _ = trimmer.trim(mesh, points[:8])
    with pytest.raises(ValueError, match="ratio"):
        _ = SampleDistanceTrimmer(max_ratio=0.0)


def test_open_square_is_recovered_after_trimming() -> None:
    samples = square(20000, 1.0, seed=5)
    function = ScreenedPoisson(
        PoissonParameters(max_depth=6, device=Device.CPU)
    ).reconstruct(samples)
    mesh = SampleDistanceTrimmer().trim(
        SurfaceExtractor().extract(function), samples.points
    )
    # Trimming keeps up to twice the sample spacing beyond the border.
    assert 4.0 < mesh.surface_area < 4.0 * (1.0 + 2.0 * 0.03) ** 2
    assert largest(np.abs(mesh.vertices[:, 2])) < 0.01
    assert average(mesh.face_normals[:, 2]) > 0.99


def test_component_filter() -> None:
    large, small = grid(10, 0.0), grid(1, 5.0)
    merged = TriangleMesh(
        np.concatenate([large.vertices, 0.1 * small.vertices]),
        np.concatenate([large.faces, small.faces + large.vertex_count]),
    )
    kept = ComponentFilter(min_area_ratio=0.5).filter(merged)
    assert kept.face_count == large.face_count
    assert (
        ComponentFilter(min_area_ratio=0.0).filter(merged).face_count
        == merged.face_count
    )
    assert (
        ComponentFilter(min_area_ratio=0.0, min_face_count=3).filter(merged).face_count
        == large.face_count
    )
    with pytest.raises(ValueError, match="area ratio"):
        _ = ComponentFilter(min_area_ratio=2.0)


def test_color_transfer() -> None:
    mesh = grid(4, 0.0)
    points = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 0.0]])
    colors = np.array([[255, 0, 0], [0, 0, 255]], dtype=np.uint8)
    colored = ColorTransferrer(neighbor_count=2).transfer(mesh, points, colors)
    assert colored.vertex_colors is not None
    np.testing.assert_array_equal(colored.vertex_colors[:1], [[255, 0, 0]])
    np.testing.assert_array_equal(colored.vertex_colors[-1:], [[0, 0, 255]])
    np.testing.assert_array_equal(colored.faces, mesh.faces)
    with pytest.raises(ValueError, match="RGB"):
        _ = ColorTransferrer().transfer(mesh, points, colors[:1])


def test_narrow_color_transfer_takes_the_nearest_color() -> None:
    mesh = grid(2, 0.0)
    points = np.array([[0.1, 0.1, 0.3], [0.9, 0.9, 0.3]])
    colors = np.array([[200, 0, 0], [0, 0, 200]], dtype=np.uint8)
    colored = ColorTransferrer(neighbor_count=2, width_ratio=0.01).transfer(
        mesh, points, colors
    )
    assert colored.vertex_colors is not None
    np.testing.assert_array_equal(
        colored.vertex_colors[[0, 8]], [[200, 0, 0], [0, 0, 200]]
    )


def test_trimmer_spaces_duplicated_samples() -> None:
    mesh = grid(10, 0.01)
    axis = np.linspace(0.0, 1.0, 21)
    x, y = np.meshgrid(axis, axis, indexing="ij")
    points = np.stack([x.ravel(), y.ravel(), np.zeros(x.size)], axis=1)
    stacked = np.concatenate([points, np.repeat(points[:1], 12, axis=0)])
    ratios = SampleDistanceTrimmer(neighbor_count=8).distance_ratios(mesh, stacked)
    assert np.all(np.isfinite(ratios))
    assert largest(ratios) < 1.0
