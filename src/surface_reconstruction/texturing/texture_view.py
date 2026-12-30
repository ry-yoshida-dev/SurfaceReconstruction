from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, Float32Array, Float64Array, Int64Array, NumericArray
from camera_parameter import CameraModel, SingleCameraParameter
from rotation import SingleRotation


@dataclass(frozen=True, eq=False)
class TextureView[M: CameraModel, S: SingleRotation]:
    """
    One photograph with its calibrated camera, a source of texture.

    Parameters
    ----------
    image : NumericArray
        Gray image with shape (H, W) or color image with shape (H, W, 3), as
        unsigned 8-bit values or floats in [0, 1]. It is stored read-only.
    camera : SingleCameraParameter[M, S]
        Intrinsics of any camera model, whose image size is (W, H), and the
        world-to-camera pose.

    Raises
    ------
    ValueError
        If the image is not (H, W) or (H, W, 3), its size differs from the
        camera's, it is neither unsigned 8-bit nor floating point, or its floats
        are not finite within [0, 1].
    """

    image: NumericArray
    camera: SingleCameraParameter[M, S]

    def __post_init__(self) -> None:
        """Validate the image against the camera and store it read-only."""
        image = np.array(self.image, copy=True)
        if image.ndim not in (2, 3) or (image.ndim == 3 and image.shape[2] != 3):
            raise ValueError("Invalid image: it must have shape (H, W) or (H, W, 3).")
        intrinsic = self.camera.intrinsic
        if image.shape[:2] != (int(intrinsic.height), int(intrinsic.width)):
            raise ValueError("Invalid image: its size must be the camera's.")
        if np.issubdtype(image.dtype, np.floating):
            if not np.all(np.isfinite(image) & (image >= 0.0) & (image <= 1.0)):
                raise ValueError("Invalid image: floats must be finite within [0, 1].")
        elif image.dtype != np.uint8:
            raise ValueError("Invalid image: it must be unsigned 8-bit or floats.")
        image.setflags(write=False)
        object.__setattr__(self, "image", image)

    @property
    def height(self) -> int:
        """Return the image height H."""
        return len(self.image)

    @property
    def width(self) -> int:
        """Return the image width W."""
        return int(np.size(self.image, 1))

    @property
    def camera_center(self) -> Float64Array:
        """Return the camera center in the world, (3,)."""
        return np.asarray(self.camera.extrinsic.camera_center, dtype=np.float64)

    def colors(self) -> Float32Array:
        """
        Return the image as RGB floats in [0, 1].

        Returns
        -------
        Float32Array
            Colors with shape (H, W, 3); a gray image repeats in the three channels.
        """
        image = np.asarray(self.image)
        values = (
            image.astype(np.float32) / 255.0
            if image.dtype == np.uint8
            else image.astype(np.float32)
        )
        if values.ndim == 2:
            values = np.repeat(values[:, :, None], 3, axis=2)
        return values

    def pixel_rays(self, rows: slice) -> tuple[Float64Array, BoolArray]:
        """
        Return the world directions of the rays through the centers of pixel rows.

        Parameters
        ----------
        rows : slice
            Rows of the image, with unit step.

        Returns
        -------
        tuple[Float64Array, BoolArray]
            Unit directions, (R, W, 3), and whether each ray is valid, (R, W).
        """
        start, stop, _ = rows.indices(self.height)
        x, y = np.meshgrid(
            np.arange(self.width, dtype=np.float64) + 0.5,
            np.arange(start, stop, dtype=np.float64) + 0.5,
        )
        directions, is_valid = self.corner_pixel_rays(
            np.stack([x.ravel(), y.ravel()], axis=1)
        )
        shape = (stop - start, self.width)
        return directions.reshape(*shape, 3), is_valid.reshape(shape)

    def corner_pixel_rays(self, pixels: Float64Array) -> tuple[Float64Array, BoolArray]:
        """
        Return the world directions of the rays through pixel coordinates.

        Parameters
        ----------
        pixels : Float64Array
            Pixel coordinates (x, y) with the origin at the corner, (P, 2).

        Returns
        -------
        tuple[Float64Array, BoolArray]
            Unit directions, (P, 3), and whether each ray is valid, (P,).
        """
        offset = self.camera.intrinsic.pixel_origin.corner_offset
        rays = self.camera.unproject(pixels + offset)
        return (
            np.asarray(rays.directions, dtype=np.float64).reshape(-1, 3),
            np.asarray(rays.is_valid, dtype=np.bool_).reshape(-1),
        )

    def is_wrapped(
        self, vertices: Float64Array, faces: Int64Array, pixels: Float64Array
    ) -> BoolArray:
        """
        Return whether the projection of each face wraps around the image.

        A panorama tears the faces behind the camera apart: their corners lie at both
        ends of the image, and the triangle between them covers what the face does
        not. The middle of a torn edge projects beyond the ends of the edge.

        Parameters
        ----------
        vertices : Float64Array
            World vertex positions, (V, 3).
        faces : Int64Array
            Vertex indices of every triangle, (F, 3).
        pixels : Float64Array
            Projections of the vertices by :meth:`to_corner_pixels`, (V, 2).

        Returns
        -------
        BoolArray
            Whether each face wraps around, (F,).
        """
        starts = faces
        ends = np.roll(faces, -1, axis=1)
        spans = np.abs(pixels[ends] - pixels[starts])
        # An edge torn by a full circle spans at least half of it.
        is_wide = spans >= 0.5 * np.array([self.width, self.height])
        face, side = np.nonzero(np.any(is_wide, axis=2))
        starts, ends = starts[face, side], ends[face, side]
        middles, is_valid = self.to_corner_pixels(
            0.5 * (vertices[starts] + vertices[ends])
        )
        shifts = np.abs(middles - 0.5 * (pixels[starts] + pixels[ends]))
        is_torn = is_valid & np.any(
            is_wide[face, side] & (shifts >= 0.5 * spans[face, side]), axis=1
        )
        is_wrapped = np.zeros(len(faces), dtype=np.bool_)
        is_wrapped[face[is_torn]] = True
        return is_wrapped

    def to_corner_pixels(self, points: Float64Array) -> tuple[Float64Array, BoolArray]:
        """
        Project world points to pixel coordinates with the origin at the corner.

        Parameters
        ----------
        points : Float64Array
            World points, (P, 3).

        Returns
        -------
        tuple[Float64Array, BoolArray]
            Pixel coordinates (x, y), (P, 2), in which pixel (i, j) covers
            [i, i + 1) x [j, j + 1), and whether each projection is valid, (P,).
        """
        projected = self.camera.project(points)
        offset = self.camera.intrinsic.pixel_origin.corner_offset
        pixels = np.asarray(projected.pixels, dtype=np.float64) - offset
        return pixels, np.asarray(projected.is_valid, dtype=np.bool_)
