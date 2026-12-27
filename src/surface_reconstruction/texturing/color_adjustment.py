from __future__ import annotations

from enum import StrEnum

from .color_adjuster import ColorAdjuster
from .color_adjusters.global_leveling import GlobalLevelingColorAdjuster
from .color_adjusters.identity import IdentityColorAdjuster


class ColorAdjustment(StrEnum):
    """
    How the colors of different views are matched across seams.

    Attributes
    ----------
    GLOBAL_LEVELING : str
        Smooth per-vertex offsets that make the views agree along the seams.
    NONE : str
        The colors of the views as they are.
    """

    GLOBAL_LEVELING = "global_leveling"
    NONE = "none"

    def build(self) -> ColorAdjuster:
        """
        Return the adjuster of this method with its default settings.

        Returns
        -------
        ColorAdjuster
            The adjuster.
        """
        match self:
            case ColorAdjustment.GLOBAL_LEVELING:
                return GlobalLevelingColorAdjuster()
            case ColorAdjustment.NONE:
                return IdentityColorAdjuster()
