from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import Float32Array, Float64Array, Int64Array, NumericArray


@dataclass(frozen=True, eq=False)
class ImageSampler:
    """
    Bilinear interpolation of an RGB image between its pixel centers.

    Positions are pixel coordinates with the origin at the outer corner, so pixel
    (i, j) covers [i, i + 1) x [j, j + 1) and is read exactly at its center
    (i + 0.5, j + 0.5). Beyond the outer pixel centers the border pixels extend.
    Only the four pixels around each position are converted to floats.

    Parameters
    ----------
    image : NumericArray
        Gray (H, W) or RGB (H, W, 3) image of 8-bit values or floats in [0, 1].
    """

    image: NumericArray

    def sample(self, positions: Float64Array) -> Float32Array:
        """
        Return the interpolated colors at positions.

        Parameters
        ----------
        positions : Float64Array
            Pixel coordinates (x, y), (P, 2).

        Returns
        -------
        Float32Array
            RGB colors in [0, 1], (P, 3); gray repeats in the three channels.
        """
        image = np.asarray(self.image)
        height, width = len(image), int(np.size(image, 1))
        flat = image.reshape(height * width, -1)
        x = np.clip(positions[:, 0] - 0.5, 0.0, width - 1.0)
        y = np.clip(positions[:, 1] - 0.5, 0.0, height - 1.0)
        left = np.minimum(np.floor(x).astype(np.int64), max(width - 2, 0))
        top = np.minimum(np.floor(y).astype(np.int64), max(height - 2, 0))
        right = np.minimum(left + 1, width - 1)
        bottom = np.minimum(top + 1, height - 1)
        scale = np.float32(1.0 / 255.0 if image.dtype == np.uint8 else 1.0)

        def read(rows: Int64Array, columns: Int64Array) -> Float32Array:
            """Return pixels as RGB floats in [0, 1], (P, 3)."""
            values = flat[rows * width + columns].astype(np.float32) * scale
            return np.asarray(np.broadcast_to(values, (len(values), 3)))

        fx = (x - left).astype(np.float32)[:, None]
        fy = (y - top).astype(np.float32)[:, None]
        upper = (1.0 - fx) * read(top, left) + fx * read(top, right)
        lower = (1.0 - fx) * read(bottom, left) + fx * read(bottom, right)
        return np.asarray((1.0 - fy) * upper + fy * lower, dtype=np.float32)
