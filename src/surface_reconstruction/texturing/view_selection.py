from __future__ import annotations

from enum import StrEnum

from .view_labeler import ViewLabeler
from .view_labelers.alpha_expansion import AlphaExpansionLabeler
from .view_labelers.best_view import BestViewLabeler


class ViewSelection(StrEnum):
    """
    How each face chooses the view that textures it.

    Attributes
    ----------
    ALPHA_EXPANSION : str
        The views of least Potts energy, by alpha-expansion: few seams.
    BEST_VIEW : str
        The best scoring view of every face: fast, with many seams.
    """

    ALPHA_EXPANSION = "alpha_expansion"
    BEST_VIEW = "best_view"

    def build(self) -> ViewLabeler:
        """
        Return the labeler of this method with its default settings.

        Returns
        -------
        ViewLabeler
            The labeler.
        """
        match self:
            case ViewSelection.ALPHA_EXPANSION:
                return AlphaExpansionLabeler()
            case ViewSelection.BEST_VIEW:
                return BestViewLabeler()
