from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import Float64Array, Int64Array


@dataclass(frozen=True, eq=False)
class ViewCandidates:
    """
    The views that see each face whole, with how well they show it.

    Parameters
    ----------
    faces : Int64Array
        Face of every candidate, (K,), sorted.
    views : Int64Array
        View of every candidate, (K,), increasing within a face.
    scores : Float64Array
        Score of every candidate, (K,), nonnegative; larger is better.
    face_count : int
        Number of faces F.
    view_count : int
        Number of views N.

    Raises
    ------
    ValueError
        If the arrays differ in length, a score is negative or not finite, or an
        index is out of range.
    """

    faces: Int64Array
    views: Int64Array
    scores: Float64Array
    face_count: int
    view_count: int

    def __post_init__(self) -> None:
        """Validate the candidates."""
        if not len(self.faces) == len(self.views) == len(self.scores):
            raise ValueError("Invalid candidates: one face, view, and score each.")
        if not np.all(np.isfinite(self.scores) & (self.scores >= 0.0)):
            raise ValueError("Invalid scores: they must be finite and nonnegative.")
        if len(self.faces) > 0 and not (
            0 <= int(np.min(self.faces))
            and int(np.max(self.faces)) < self.face_count
            and 0 <= int(np.min(self.views))
            and int(np.max(self.views)) < self.view_count
        ):
            raise ValueError("Invalid candidates: an index is out of range.")

    @classmethod
    def from_faces(
        cls,
        faces: Int64Array,
        views: Int64Array,
        scores: Float64Array,
        face_count: int,
        view_count: int,
    ) -> ViewCandidates:
        """
        Return candidates sorted by face, then view.

        Parameters
        ----------
        faces : Int64Array
            Face of every candidate, (K,).
        views : Int64Array
            View of every candidate, (K,).
        scores : Float64Array
            Score of every candidate, (K,).
        face_count : int
            Number of faces F.
        view_count : int
            Number of views N.

        Returns
        -------
        ViewCandidates
            The sorted candidates.
        """
        order = np.lexsort((views, faces))
        return cls(
            faces=np.asarray(faces[order], dtype=np.int64),
            views=np.asarray(views[order], dtype=np.int64),
            scores=np.asarray(scores[order], dtype=np.float64),
            face_count=face_count,
            view_count=view_count,
        )

    def best_views(self) -> Int64Array:
        """
        Return the view of the highest score for every face.

        Returns
        -------
        Int64Array
            View of every face, (F,); -1 for faces without candidates, and the
            lowest view among equal scores.
        """
        best = np.full(self.face_count, -1, dtype=np.int64)
        order = np.lexsort((self.views, -self.scores, self.faces))
        is_first = np.ones(len(order), dtype=np.bool_)
        is_first[1:] = np.not_equal(self.faces[order][1:], self.faces[order][:-1])
        chosen = order[is_first]
        best[self.faces[chosen]] = self.views[chosen]
        return best

    def face_maxima(self) -> Float64Array:
        """
        Return the highest score of every face.

        Returns
        -------
        Float64Array
            Scores, (F,); zero for faces without candidates.
        """
        maxima = np.zeros(self.face_count, dtype=np.float64)
        if len(self.faces) == 0:
            return maxima
        is_start = np.ones(len(self.faces), dtype=np.bool_)
        is_start[1:] = np.not_equal(self.faces[1:], self.faces[:-1])
        starts = np.flatnonzero(is_start)
        maxima[self.faces[starts]] = np.maximum.reduceat(self.scores, starts)
        return maxima
