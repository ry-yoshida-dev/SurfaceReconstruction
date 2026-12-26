from __future__ import annotations

import numpy as np
import torch
from array_type import Float64Array

SUPPORT_RADIUS = 1.5
"""Half width of the support of the quadratic B-spline, in cells."""

REFINEMENT_WEIGHTS: tuple[float, float, float, float] = (0.25, 0.75, 0.75, 0.25)
"""
Two-scale weights: a coarse B-spline is the sum of four fine ones.

The coarse B-spline of node p equals the weighted sum of the fine B-splines of nodes
2p - 1, 2p, 2p + 1, and 2p + 2.
"""


def quadratic_bspline(t: Float64Array) -> Float64Array:
    """
    Evaluate the centered quadratic B-spline, which integrates to one.

    Parameters
    ----------
    t : Float64Array
        Offsets from the center, in cells.

    Returns
    -------
    Float64Array
        Values of the same shape, zero outside (-1.5, 1.5).
    """
    a = np.abs(t)
    return np.where(a < 0.5, 0.75 - a**2, np.where(a < 1.5, 0.5 * (1.5 - a) ** 2, 0.0))


def quadratic_bspline_tensor(t: torch.Tensor) -> torch.Tensor:
    """
    Evaluate the centered quadratic B-spline on a tensor.

    Parameters
    ----------
    t : torch.Tensor
        Offsets from the center, in cells.

    Returns
    -------
    torch.Tensor
        Values of the same shape and type, zero outside (-1.5, 1.5).
    """
    a = torch.abs(t)
    return torch.where(
        a < 0.5, 0.75 - a**2, torch.where(a < 1.5, 0.5 * (1.5 - a) ** 2, 0.0)
    )


def quadratic_bspline_derivative(t: Float64Array) -> Float64Array:
    """
    Evaluate the derivative of the centered quadratic B-spline.

    Parameters
    ----------
    t : Float64Array
        Offsets from the center, in cells.

    Returns
    -------
    Float64Array
        Derivatives with respect to t, of the same shape.
    """
    a = np.abs(t)
    return np.where(a < 0.5, -2.0 * t, np.where(a < 1.5, -np.sign(t) * (1.5 - a), 0.0))
