from __future__ import annotations

from abc import ABC, abstractmethod

from array_type import Int64Array

from ..mesh.face_adjacency import FaceAdjacency
from .view_candidates import ViewCandidates


class ViewLabeler(ABC):
    """Choice of the view that textures each face."""

    @abstractmethod
    def label(self, candidates: ViewCandidates, adjacency: FaceAdjacency) -> Int64Array:
        """
        Return the view of every face.

        Parameters
        ----------
        candidates : ViewCandidates
            The candidate views of every face, with their scores.
        adjacency : FaceAdjacency
            The pairs of faces that share an edge.

        Returns
        -------
        Int64Array
            View of every face, (F,), one of its candidates; -1 for faces without
            candidates.
        """
