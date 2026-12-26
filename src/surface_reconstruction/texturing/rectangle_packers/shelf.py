from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import Int64Array

from ..rectangle_packer import RectanglePacker


@dataclass(frozen=True)
class ShelfPacker(RectanglePacker):
    """
    Shelves of rectangles sorted by decreasing height (next fit).

    Each rectangle goes right of the previous one on the current shelf, or starts a
    shelf below it, or a page. Fast, and tight when heights are alike.
    """

    @override
    def pack(self, sizes: Int64Array, page_size: int) -> tuple[Int64Array, Int64Array]:
        """
        Place the rectangles shelf by shelf.

        See :meth:`RectanglePacker.pack`.
        """
        order = np.lexsort((-sizes[:, 0], -sizes[:, 1]))
        pages = np.zeros(len(sizes), dtype=np.int64)
        positions = np.zeros((len(sizes), 2), dtype=np.int64)
        page, x, y, shelf = 0, 0, 0, 0
        for position in range(len(order)):
            index = order.item(position)
            width, height = sizes.item(index, 0), sizes.item(index, 1)
            if x + width > page_size:
                x, y, shelf = 0, y + shelf, 0
            if y + height > page_size:
                page, x, y, shelf = page + 1, 0, 0, 0
            pages[index] = page
            positions[index] = (x, y)
            x += width
            shelf = max(shelf, height)
        return pages, positions
