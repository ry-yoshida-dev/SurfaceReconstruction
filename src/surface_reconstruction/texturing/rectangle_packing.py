from __future__ import annotations

from enum import StrEnum

from .rectangle_packer import RectanglePacker
from .rectangle_packers.max_rects import MaxRectsPacker
from .rectangle_packers.shelf import ShelfPacker


class RectanglePacking(StrEnum):
    """
    How texture charts are placed on the atlas pages.

    Attributes
    ----------
    MAX_RECTS : str
        Maximal free rectangles with the best short side fit: the tightest.
    SHELF : str
        Shelves of decreasing height: the fastest.
    """

    MAX_RECTS = "max_rects"
    SHELF = "shelf"

    def build(self) -> RectanglePacker:
        """
        Return the packer of this method.

        Returns
        -------
        RectanglePacker
            The packer.
        """
        match self:
            case RectanglePacking.MAX_RECTS:
                return MaxRectsPacker()
            case RectanglePacking.SHELF:
                return ShelfPacker()
