from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import Int64Array

from ..rectangle_packer import RectanglePacker


@dataclass(frozen=True)
class MaxRectsPacker(RectanglePacker):
    """
    Maximal free rectangles with the best short side fit (Jylänki, 2010).

    The free space of each page is kept as the maximal empty rectangles, which may
    overlap. Rectangles, largest first, go into the free rectangle that leaves the
    shortest leftover side, on the first page where one fits; the free rectangles
    they cut are split into their maximal remainders and those inside others are
    dropped. Among the common methods it packs the tightest.
    """

    @override
    def pack(self, sizes: Int64Array, page_size: int) -> tuple[Int64Array, Int64Array]:
        """
        Place the rectangles in the maximal free rectangles.

        See :meth:`RectanglePacker.pack`.
        """
        order = np.lexsort((-np.min(sizes, axis=1), -np.prod(sizes, axis=1)))
        pages = np.zeros(len(sizes), dtype=np.int64)
        positions = np.zeros((len(sizes), 2), dtype=np.int64)
        # Free rectangles (x, y, width, height) of every page.
        free: list[Int64Array] = []
        for rank in range(len(order)):
            index = order.item(rank)
            width, height = sizes.item(index, 0), sizes.item(index, 1)
            is_placed = False
            for page, rectangles in enumerate(free):
                position = self._best(rectangles, width, height)
                if position is None:
                    continue
                free[page] = self._split(rectangles, *position, width, height)
                pages[index] = page
                positions[index] = position
                is_placed = True
                break
            if not is_placed:
                page = len(free)
                whole = np.array([[0, 0, page_size, page_size]], dtype=np.int64)
                free.append(self._split(whole, 0, 0, width, height))
                pages[index] = page
                positions[index] = (0, 0)
        return pages, positions

    @staticmethod
    def _best(
        rectangles: Int64Array, width: int, height: int
    ) -> tuple[int, int] | None:
        """Return the corner of the free rectangle of best short side fit, if any."""
        spare_width = rectangles[:, 2] - width
        spare_height = rectangles[:, 3] - height
        is_fit = (spare_width >= 0) & (spare_height >= 0)
        if not np.any(is_fit):
            return None
        short = np.where(
            is_fit, np.minimum(spare_width, spare_height), np.iinfo(np.int64).max
        )
        long = np.where(
            is_fit, np.maximum(spare_width, spare_height), np.iinfo(np.int64).max
        )
        best = np.lexsort((long, short)).item(0)
        return rectangles.item(best, 0), rectangles.item(best, 1)

    @staticmethod
    def _split(
        rectangles: Int64Array, x: int, y: int, width: int, height: int
    ) -> Int64Array:
        """Cut a placed rectangle out of the free rectangles and keep the maximal."""
        left, top = rectangles[:, 0], rectangles[:, 1]
        right = left + rectangles[:, 2]
        bottom = top + rectangles[:, 3]
        is_cut = (left < x + width) & (right > x) & (top < y + height) & (bottom > y)
        kept = rectangles[~is_cut]
        cut = rectangles[is_cut]
        cl, ct = cut[:, 0], cut[:, 1]
        cr, cb = cl + cut[:, 2], ct + cut[:, 3]
        pieces = np.concatenate(
            [
                np.stack([cl, ct, x - cl, cut[:, 3]], axis=1),
                np.stack(
                    [np.full_like(cl, x + width), ct, cr - (x + width), cut[:, 3]],
                    axis=1,
                ),
                np.stack([cl, ct, cut[:, 2], y - ct], axis=1),
                np.stack(
                    [cl, np.full_like(ct, y + height), cut[:, 2], cb - (y + height)],
                    axis=1,
                ),
            ]
        )
        pieces = pieces[(pieces[:, 2] > 0) & (pieces[:, 3] > 0)]
        # The kept rectangles contain no other: a piece lies inside a rectangle
        # that no kept one is inside. Drop the pieces that another rectangle
        # contains (of equal pieces, all but the first).
        others = np.concatenate([kept, pieces])
        px, py = pieces[:, 0], pieces[:, 1]
        qx, qy = px + pieces[:, 2], py + pieces[:, 3]
        ox, oy = others[:, 0], others[:, 1]
        rx, ry = ox + others[:, 2], oy + others[:, 3]
        contains = (
            (ox[None, :] <= px[:, None])
            & (oy[None, :] <= py[:, None])
            & (rx[None, :] >= qx[:, None])
            & (ry[None, :] >= qy[:, None])
        )
        is_equal = np.logical_and(
            np.logical_and(
                np.equal(ox[None, :], px[:, None]), np.equal(oy[None, :], py[:, None])
            ),
            np.logical_and(
                np.equal(rx[None, :], qx[:, None]), np.equal(ry[None, :], qy[:, None])
            ),
        )
        # Each piece equals itself, at column len(kept) + its index.
        own = len(kept) + np.arange(len(pieces))
        column = np.arange(len(others))
        is_dominated = np.any(
            contains & ~is_equal | (is_equal & (column[None, :] < own[:, None])),
            axis=1,
        )
        return np.concatenate([kept, pieces[~is_dominated]])
