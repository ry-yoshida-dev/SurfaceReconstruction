from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from array_type import Float64Array

from surface_reconstruction import (
    Device,
    KernelBackend,
    OrientedPoints,
    PoissonParameters,
    Precision,
    ScreenedPoisson,
    SurfaceExtractor,
)
from surface_reconstruction.poisson.bspline_integrals import BSplineIntegrals
from surface_reconstruction.poisson.laplacian_kernels import (
    MetalLaplacianKernel,
    TensorLaplacianKernel,
)
from surface_reconstruction.poisson.level_samples import LevelSamples
from surface_reconstruction.poisson.level_transfer import LevelTransfer
from surface_reconstruction.poisson.marching_cubes_table import MarchingCubesTable
from surface_reconstruction.poisson.poisson_octree import PoissonOctree

from .surfaces import (
    average,
    euler_characteristic,
    is_closed_oriented_manifold,
    largest,
    sphere,
    torus,
)

HAS_MPS = torch.backends.mps.is_available()


def test_parameters_validation() -> None:
    with pytest.raises(ValueError, match="depths"):
        _ = PoissonParameters(max_depth=4, full_depth=5)
    with pytest.raises(ValueError, match="samples per node"):
        _ = PoissonParameters(samples_per_node=0.0)
    with pytest.raises(ValueError, match="scale"):
        _ = PoissonParameters(scale=0.9)


def test_integrals_inside_and_at_the_boundary() -> None:
    integrals = BSplineIntegrals(4)
    h = integrals.cell_width
    np.testing.assert_allclose(integrals.mass[5:6] * 120.0 / h, [[1, 26, 66, 26, 1]])
    np.testing.assert_allclose(
        integrals.stiffness[5:6] * 6.0 * h, [[-1, -2, 6, -2, -1]]
    )
    np.testing.assert_allclose(
        integrals.gradient[5:6] * 24.0, [[1, 10, 0, -10, -1]], atol=1e-12
    )
    # The B-splines sum to one on [0, 1], so each row of the mass sums to the
    # integral of its B-spline over the domain, and a constant has no gradient.
    mass_sums = np.sum(integrals.mass, axis=1)[: integrals.node_count] / h
    np.testing.assert_allclose(mass_sums[[0, 1, 2]], [1 / 6, 5 / 6, 1.0])
    np.testing.assert_allclose(np.sum(integrals.stiffness, axis=1), 0.0, atol=1e-9)
    np.testing.assert_array_equal(integrals.mass[integrals.node_count :], 0.0)


def octree() -> PoissonOctree:
    rng = np.random.default_rng(0)
    points = rng.uniform(0.3, 0.7, size=(3000, 3))
    return PoissonOctree.build(
        points, np.ones(len(points)), 6, 3, 1.5, torch.device("cpu"), torch.float64
    )


def test_octree_nests() -> None:
    levels = octree().levels
    for coarse, fine in zip(levels[:-1], levels[1:], strict=True):
        index = fine.unknown_index
        bricks = fine.brick_coordinates[(index // 512).numpy()]
        local = index.numpy() % 512
        nodes = bricks * 8 + np.stack(
            [local // 64, (local // 8) % 8, local % 8], axis=1
        )
        # Shifted node s = i + 1 has the parent floor(i / 2) + 1.
        parents = torch.as_tensor((nodes - 1) // 2 + 1)
        found = coarse.lookup(parents)
        assert bool(torch.all(found < coarse.size))
        assert bool(torch.all(coarse.is_unknown[found]))


def test_prolongation_is_exact_and_restriction_is_its_transpose() -> None:
    levels = octree().levels
    rng = np.random.default_rng(1)
    queries = torch.as_tensor(rng.uniform(0.0, 1.0, size=(2000, 3)))
    for coarse, fine in zip(levels[:-1], levels[1:], strict=True):
        transfer = LevelTransfer(fine)
        values = torch.randn(coarse.size, dtype=torch.float64) * coarse.is_unknown
        prolonged = transfer.prolong(values)
        coarse_samples = LevelSamples.locate(coarse, queries)
        fine_samples = LevelSamples.locate(fine, queries)
        expected = torch.zeros(len(queries), dtype=torch.float64)
        expected[coarse_samples.point_index] = coarse_samples.evaluate(values)
        # Exact wherever the queries touch an unknown node of the finer level.
        unknown = fine.pad(fine.is_unknown.to(torch.float64))[fine_samples.nodes]
        is_checked = torch.sum(unknown, dim=1) > 0
        actual = fine_samples.evaluate(prolonged)
        torch.testing.assert_close(
            actual[is_checked], expected[fine_samples.point_index][is_checked]
        )
        residual = torch.randn(fine.size, dtype=torch.float64)
        left = torch.dot(prolonged, residual)
        right = torch.dot(values, transfer.restrict(residual, coarse.size))
        torch.testing.assert_close(left, right)


def banded(table: Float64Array) -> Float64Array:
    """Return the square matrix whose row s holds table[s] around the diagonal."""
    count = len(table)
    matrix = np.zeros((count, count + 4))
    rows = np.arange(count)
    for k in range(5):
        matrix[rows, rows + k] = table[:, k]
    return matrix[:, 2:-2]


def along(matrix: Float64Array, grid: Float64Array, axis: int) -> Float64Array:
    """Apply a matrix along one axis of a grid."""
    return np.moveaxis(np.tensordot(matrix, grid, axes=([1], [axis])), 0, axis)


def test_tensor_kernel_matches_a_dense_product() -> None:
    level = octree().levels[4]
    values = torch.randn(level.size, dtype=torch.float64) * level.is_unknown
    products = TensorLaplacianKernel(chunk_size=1000).apply(level, level.halo(values))
    mass = banded(level.integrals.mass)
    stiffness = banded(level.integrals.stiffness)
    index = level.unknown_index.numpy()
    bricks = level.brick_coordinates[index // 512]
    local = index % 512
    nodes = bricks * 8 + np.stack([local // 64, (local // 8) % 8, local % 8], axis=1)
    count = len(mass)
    flat = np.ravel_multi_index((nodes[:, 0], nodes[:, 1], nodes[:, 2]), (count,) * 3)
    flat_grid = np.zeros(count**3)
    flat_grid[flat] = values[level.unknown_index].numpy()
    grid = flat_grid.reshape(count, count, count)
    dense = (
        along(stiffness, along(mass, along(mass, grid, 2), 1), 0)
        + along(mass, along(stiffness, along(mass, grid, 2), 1), 0)
        + along(mass, along(mass, along(stiffness, grid, 2), 1), 0)
    )
    np.testing.assert_allclose(
        products.numpy(), np.take(dense.reshape(-1), flat), atol=1e-12
    )


@pytest.mark.skipif(not HAS_MPS, reason="needs an Apple GPU")
def test_metal_kernel_matches_the_tensor_kernel() -> None:
    rng = np.random.default_rng(2)
    points = rng.uniform(0.3, 0.7, size=(3000, 3))
    level = PoissonOctree.build(
        points, np.ones(len(points)), 6, 3, 1.5, torch.device("mps"), torch.float32
    ).levels[6]
    halo = level.halo(torch.randn(level.size, device="mps") * level.is_unknown)
    metal = MetalLaplacianKernel().apply(level, halo)
    tensor = TensorLaplacianKernel().apply(level, halo)
    torch.testing.assert_close(metal, tensor, rtol=1e-5, atol=1e-6)


def test_backend_selection() -> None:
    cpu = torch.device("cpu")
    assert KernelBackend.AUTO.resolve(cpu, torch.float32) is KernelBackend.TENSOR
    assert KernelBackend.AUTO.resolve(cpu, torch.float64) is KernelBackend.TENSOR
    with pytest.raises(ValueError, match="METAL"):
        _ = KernelBackend.METAL.resolve(cpu, torch.float32)


def test_marching_cubes_table() -> None:
    table = MarchingCubesTable.build()
    counts = np.diff(table.triangle_offsets)
    assert counts[0] == 0 and counts[255] == 0
    assert counts[1] == 1 and counts[3] == 2
    assert largest(counts.astype(np.float64)) <= 5
    # Each pattern's triangles have their vertices on exactly the crossed edges.
    for pattern in range(256):
        edges = table.triangle_edges[
            table.triangle_offsets[pattern] : table.triangle_offsets[pattern + 1]
        ]
        bits = (pattern >> np.arange(8)) & 1
        crossed = np.nonzero(
            np.not_equal(bits[table.edge_corners[:, 0]], bits[table.edge_corners[:, 1]])
        )[0]
        np.testing.assert_array_equal(np.unique(edges), crossed)


def test_sphere_is_recovered_watertight() -> None:
    center = np.array([0.3, -0.2, 0.1])
    samples = sphere(20000, 1.0, center, seed=3)
    parameters = PoissonParameters(
        max_depth=6, device=Device.CPU, precision=Precision.DOUBLE
    )
    function = ScreenedPoisson(parameters).reconstruct(samples)
    mesh = SurfaceExtractor().extract(function)
    radii = np.linalg.norm(mesh.vertices - center, axis=1)
    cell = 2.2 * parameters.scale / 64
    assert math.sqrt(average((radii - 1.0) ** 2)) < 0.05 * cell
    assert is_closed_oriented_manifold(mesh)
    assert euler_characteristic(mesh) == 2
    outward = np.sum(
        mesh.face_normals * (mesh.vertices[mesh.faces].mean(axis=1) - center), axis=1
    )
    assert np.all(outward > 0.0)
    values = function.evaluate(np.stack([center, center + [1.05, 0.0, 0.0]]))
    assert values[0] < function.iso_value < values[1]


def test_torus_has_genus_one() -> None:
    samples = torus(30000, 1.0, 0.35, seed=4)
    function = ScreenedPoisson(
        PoissonParameters(max_depth=6, device=Device.CPU)
    ).reconstruct(samples)
    mesh = SurfaceExtractor().extract(function)
    assert is_closed_oriented_manifold(mesh)
    assert euler_characteristic(mesh) == 0


def test_single_and_double_precision_agree() -> None:
    samples = sphere(5000, 1.0, np.zeros(3), seed=6)
    queries = np.random.default_rng(7).uniform(-1.2, 1.2, size=(500, 3))
    values = [
        ScreenedPoisson(
            PoissonParameters(max_depth=5, device=Device.CPU, precision=precision)
        )
        .reconstruct(samples)
        .evaluate(queries)
        for precision in Precision
    ]
    np.testing.assert_allclose(values[0], values[1], atol=1e-4)


def test_plain_poisson_without_screening() -> None:
    samples = sphere(5000, 1.0, np.zeros(3), seed=8)
    plain = ScreenedPoisson(
        PoissonParameters(max_depth=5, device=Device.CPU, screening_weight=0.0)
    )
    function = plain.reconstruct(samples)
    mesh = SurfaceExtractor().extract(function)
    radii = np.linalg.norm(mesh.vertices, axis=1)
    assert abs(average(radii) - 1.0) < 0.05


def test_octree_stops_where_no_cell_is_full() -> None:
    samples = sphere(2000, 1.0, np.zeros(3), seed=9)
    parameters = PoissonParameters(
        max_depth=8, full_depth=3, samples_per_node=20.0, device=Device.CPU
    )
    mesh = SurfaceExtractor().extract(ScreenedPoisson(parameters).reconstruct(samples))
    assert is_closed_oriented_manifold(mesh)
    lone = sphere(2, 1.0, np.zeros(3), seed=10)
    function = ScreenedPoisson(PoissonParameters(device=Device.CPU)).reconstruct(lone)
    assert function.max_depth == PoissonParameters().full_depth


def test_sparse_side_follows_the_coarser_field() -> None:
    dense = sphere(60000, 1.0, np.zeros(3), seed=11)
    keep = (dense.points[:, 2] > 0.0) | (
        np.random.default_rng(12).random(len(dense.points)) < 0.03
    )
    samples = OrientedPoints(points=dense.points[keep], normals=dense.normals[keep])
    parameters = PoissonParameters(
        max_depth=7,
        full_depth=4,
        device=Device.CPU,
        precision=Precision.DOUBLE,
        iterations=200,
        tolerance=1e-8,
    )
    mesh = SurfaceExtractor().extract(ScreenedPoisson(parameters).reconstruct(samples))
    radii = np.linalg.norm(mesh.vertices, axis=1)
    is_sparse = mesh.vertices[:, 2] < -0.2
    assert math.sqrt(average((radii[is_sparse] - 1.0) ** 2)) < 1.5e-3


def test_function_is_undefined_outside_the_cube() -> None:
    samples = sphere(3000, 1.0, np.zeros(3), seed=13)
    function = ScreenedPoisson(
        PoissonParameters(max_depth=5, device=Device.CPU)
    ).reconstruct(samples)
    values = function.evaluate(np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]]))
    np.testing.assert_array_equal(np.isnan(values), [False, True])
