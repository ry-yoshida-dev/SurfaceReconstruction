from __future__ import annotations

import numpy as np
from array_type import Float64Array

from surface_reconstruction import OrientedPoints, TriangleMesh


def sphere(
    count: int, radius: float, center: Float64Array, seed: int
) -> OrientedPoints:
    """Sample a sphere uniformly, with outward normals."""
    rng = np.random.default_rng(seed)
    normals = rng.normal(size=(count, 3))
    normals /= np.sqrt(np.sum(normals**2, axis=1, keepdims=True))
    return OrientedPoints(points=center + radius * normals, normals=normals)


def torus(count: int, major: float, minor: float, seed: int) -> OrientedPoints:
    """Sample a torus around the z-axis, area-uniformly, with outward normals."""
    rng = np.random.default_rng(seed)
    u = rng.uniform(0.0, 2.0 * np.pi, size=4 * count)
    v = rng.uniform(0.0, 2.0 * np.pi, size=4 * count)
    # Accept by the area element, which grows with the distance from the axis.
    is_kept = rng.uniform(0.0, major + minor, size=4 * count) < major + minor * np.cos(
        v
    )
    u, v = u[is_kept][:count], v[is_kept][:count]
    normals = np.stack(
        [np.cos(v) * np.cos(u), np.cos(v) * np.sin(u), np.sin(v)], axis=1
    )
    centers = major * np.stack([np.cos(u), np.sin(u), np.zeros_like(u)], axis=1)
    return OrientedPoints(points=centers + minor * normals, normals=normals)


def square(count: int, half_width: float, seed: int) -> OrientedPoints:
    """Sample the square |x|, |y| <= half_width of the plane z = 0, facing +z."""
    rng = np.random.default_rng(seed)
    xy = rng.uniform(-half_width, half_width, size=(count, 2))
    points = np.concatenate([xy, np.zeros((count, 1))], axis=1)
    normals = np.tile([0.0, 0.0, 1.0], (count, 1))
    return OrientedPoints(points=points, normals=normals)


def euler_characteristic(mesh: TriangleMesh) -> int:
    """Return V - E + F of a mesh."""
    edges = np.sort(
        np.concatenate(
            [mesh.faces[:, [0, 1]], mesh.faces[:, [1, 2]], mesh.faces[:, [2, 0]]]
        ),
        axis=1,
    )
    edge_count = len(np.unique(edges[:, 0] * mesh.vertex_count + edges[:, 1]))
    return mesh.vertex_count - edge_count + mesh.face_count


def is_closed_oriented_manifold(mesh: TriangleMesh) -> bool:
    """Return whether every directed edge occurs once and its reverse once."""
    edges = np.concatenate(
        [mesh.faces[:, [0, 1]], mesh.faces[:, [1, 2]], mesh.faces[:, [2, 0]]]
    )
    forward = edges[:, 0] * mesh.vertex_count + edges[:, 1]
    backward = edges[:, 1] * mesh.vertex_count + edges[:, 0]
    is_unique = len(np.unique(forward)) == len(forward)
    return bool(is_unique and np.all(np.isin(forward, backward)))


def largest(values: Float64Array) -> float:
    """Return the largest of the values."""
    return np.max(np.asarray(values, dtype=np.float64), keepdims=True).item()


def average(values: Float64Array) -> float:
    """Return the mean of the values."""
    return np.mean(np.asarray(values, dtype=np.float64), keepdims=True).item()
