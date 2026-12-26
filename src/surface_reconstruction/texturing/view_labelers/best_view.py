from __future__ import annotations

from dataclasses import dataclass
from typing import override

from array_type import Int64Array

from ...mesh.face_adjacency import FaceAdjacency
from ..view_candidates import ViewCandidates
from ..view_labeler import ViewLabeler


@dataclass(frozen=True)
class BestViewLabeler(ViewLabeler):
    """
    Every face takes its best scoring view, regardless of its neighbors.

    Fast, but neighbors often take different views, so the texture has many seams.
    """

    @override
    def label(self, candidates: ViewCandidates, adjacency: FaceAdjacency) -> Int64Array:
        """
        Return the best view of every face.

        See :meth:`ViewLabeler.label`.
        """
        return candidates.best_views()
