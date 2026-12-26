from __future__ import annotations

from abc import ABC, abstractmethod

from array_type import Int64Array


class RectanglePacker(ABC):
    """Placement of rectangles on square pages without overlap."""

    @abstractmethod
    def pack(self, sizes: Int64Array, page_size: int) -> tuple[Int64Array, Int64Array]:
        """
        Place rectangles on as few pages as the method finds.

        Parameters
        ----------
        sizes : Int64Array
            Width and height of every rectangle, (R, 2), each in [1, page_size].
        page_size : int
            Width and height of a page.

        Returns
        -------
        tuple[Int64Array, Int64Array]
            Page of every rectangle, (R,), and the position of its top-left corner
            on the page, (R, 2).
        """
