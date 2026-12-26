from __future__ import annotations

import math

import numpy as np
from array_type import Float64Array
from camera_parameter import (
    PinholeCameraModel,
    PixelOrigin,
    SingleCameraParameter,
    SingleExtrinsic,
    SingleIntrinsic,
)
from cartesian_axis import CoordinateHandedness
from handedness_rotation import SingleHandedRotation
from rotation import RotationMatrix

from surface_reconstruction import Device, TextureView, TriangleMesh
from surface_reconstruction.texturing import MeshRasterizer

type PinholeView = TextureView[PinholeCameraModel, RotationMatrix]


def look_at(
    center: Float64Array, target: Float64Array, width: int, height: int, focal: float
) -> SingleCameraParameter[PinholeCameraModel, RotationMatrix]:
    """Return a pinhole camera at a center looking at a target, z up."""
    forward = target - center
    forward = forward / np.linalg.norm(forward)
    up = (
        np.array([0.0, 0.0, 1.0])
        if abs(forward.item(2)) < 0.99
        else np.array([0.0, 1.0, 0.0])
    )
    right = np.cross(forward, up)
    right = right / np.linalg.norm(right)
    rotation = np.stack([right, np.cross(forward, right), forward])
    intrinsic = SingleIntrinsic(
        camera_model=PinholeCameraModel.create(
            fx=focal, fy=focal, cx=(width - 1) / 2, cy=(height - 1) / 2
        ),
        image_size=np.array([width, height]),
        pixel_origin=PixelOrigin.CENTER,
    )
    return SingleCameraParameter(
        intrinsic=intrinsic,
        extrinsic=SingleExtrinsic(
            rotation=SingleHandedRotation(
                rotation=RotationMatrix(value=rotation),
                coordinate_handedness=CoordinateHandedness.RIGHT,
            ),
            translation=-rotation @ center,
        ),
    )


def pattern(points: Float64Array) -> Float64Array:
    """Return a smooth RGB pattern in [0.1, 0.9] of world points, (P, 3)."""
    waves = np.stack(
        [
            np.sin(3.0 * points[:, 0]),
            np.sin(3.0 * points[:, 1] + 1.0),
            np.cos(3.0 * points[:, 2]),
        ],
        axis=1,
    )
    return np.asarray(0.5 + 0.4 * waves, dtype=np.float64)


def photographs(
    mesh: TriangleMesh, count: int, gains: list[float] | None = None
) -> list[PinholeView]:
    """Render the pattern on a mesh from cameras on a circle around the origin."""
    views: list[PinholeView] = []
    width, height = 200, 150
    rasterizer = MeshRasterizer(device=Device.CPU)
    for index in range(count):
        angle = 2.0 * math.pi * index / count
        center = np.array(
            [3.5 * math.cos(angle), 3.5 * math.sin(angle), 0.8 * math.sin(3.0 * angle)]
        )
        camera = look_at(center, np.zeros(3), width, height, 160.0)
        blank = TextureView(image=np.zeros((height, width, 3), np.uint8), camera=camera)
        raster = rasterizer.rasterize(blank, mesh.vertices, mesh.faces)
        directions, _ = blank.pixel_rays(slice(0, height))
        depth = np.asarray(raster.depth.numpy(), dtype=np.float64)
        is_hit = np.isfinite(depth)
        image = np.zeros((height, width, 3))
        image[is_hit] = pattern(center + depth[is_hit, None] * directions[is_hit])
        if gains is not None:
            image = image * gains[index]
        pixels = np.rint(np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8)
        views.append(TextureView(image=pixels, camera=camera))
    return views
