from __future__ import annotations

from enum import StrEnum


class DataTerm(StrEnum):
    """
    How well a view shows a face, the score that view selection maximizes.

    Attributes
    ----------
    GRADIENT_MAGNITUDE : str
        The integral of the image gradient magnitude over the projected face
        (Waechter et al., 2014): large for close, frontal, and sharp views, and low
        for blurred ones.
    PROJECTED_AREA : str
        The area of the projected face in pixels: large for close and frontal views,
        blind to blur.
    """

    GRADIENT_MAGNITUDE = "gradient_magnitude"
    PROJECTED_AREA = "projected_area"
