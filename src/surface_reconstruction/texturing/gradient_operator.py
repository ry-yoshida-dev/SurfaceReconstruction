from __future__ import annotations

from enum import StrEnum

import numpy as np
from array_type import Float64Array


class GradientOperator(StrEnum):
    """
    Finite-difference kernel of the image gradient.

    Attributes
    ----------
    SOBEL : str
        Sobel kernel, smoothing across the derivative with weights (1, 2, 1).
    SCHARR : str
        Scharr kernel, weights (3, 10, 3): closer to rotation invariance.
    """

    SOBEL = "sobel"
    SCHARR = "scharr"

    def kernel(self) -> Float64Array:
        """
        Return the horizontal derivative kernel, normalized to unit gain on a ramp.

        Returns
        -------
        Float64Array
            Kernel (3, 3) whose correlation with the image is d/dx; its transpose
            gives d/dy.
        """
        match self:
            case GradientOperator.SOBEL:
                smoothing = np.array([1.0, 2.0, 1.0], dtype=np.float64)
            case GradientOperator.SCHARR:
                smoothing = np.array([3.0, 10.0, 3.0], dtype=np.float64)
        derivative = np.array([-1.0, 0.0, 1.0], dtype=np.float64)
        return smoothing[:, None] * derivative[None, :] / (2.0 * np.sum(smoothing))
