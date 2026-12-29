from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import Int64Array
from graph_analysis import EdgeDirection, WeightMatrix
from graph_analysis.algorithms import AlphaExpansion, LabelCosts, MaximumFlowMethod

from ...mesh.face_adjacency import FaceAdjacency
from ..view_candidates import ViewCandidates
from ..view_labeler import ViewLabeler


@dataclass(frozen=True)
class AlphaExpansionLabeler(ViewLabeler):
    """
    Views that minimize a Potts energy, by alpha-expansion (Boykov et al., 2001).

    The energy (Waechter et al., 2014; Lempitsky and Ivanov, 2007) sums a data cost
    per face, one minus its score over the best score of the face, and the
    smoothness weight for every pair of adjacent faces with different views, so
    views win over large patches and seams are few. Starting from the best views,
    each expansion move lets every face that the view sees switch to it at once,
    the optimal such move being a minimum cut (Kolmogorov and Zabih, 2004); moves
    repeat over the views until every view in a row fails to lower the energy, or
    a whole cycle lowers it by less than the tolerance. The minimization is the
    ``AlphaExpansion`` of GraphAnalysis.

    Parameters
    ----------
    smoothness_weight : float, default 1.0
        Cost of a seam between two faces, relative to the data cost range [0, 1].
    max_cycles : int, default 8
        Largest number of cycles over the views.
    cycle_tolerance : float, default 1e-4
        Relative energy decrease of a cycle below which the moves stop; 0 runs
        until no move lowers the energy.
    maximum_flow_method : MaximumFlowMethod, default MaximumFlowMethod.DINIC
        Maximum flow algorithm of the moves.

    Raises
    ------
    ValueError
        If a value is out of range.
    """

    smoothness_weight: float = 1.0
    max_cycles: int = 8
    cycle_tolerance: float = 1e-4
    maximum_flow_method: MaximumFlowMethod = MaximumFlowMethod.DINIC

    def __post_init__(self) -> None:
        """Validate the settings."""
        if not self.smoothness_weight >= 0.0:
            raise ValueError("Invalid smoothness weight: it must be nonnegative.")
        if self.max_cycles < 0:
            raise ValueError("Invalid cycle count: it must be nonnegative.")
        if not self.cycle_tolerance >= 0.0:
            raise ValueError("Invalid cycle tolerance: it must be nonnegative.")

    @override
    def label(self, candidates: ViewCandidates, adjacency: FaceAdjacency) -> Int64Array:
        """
        Return the views of least energy found.

        See :meth:`ViewLabeler.label`.
        """
        maxima = candidates.face_maxima()
        face_maxima = maxima[candidates.faces]
        costs = 1.0 - np.divide(
            candidates.scores,
            face_maxima,
            out=np.ones(len(candidates.scores)),
            where=face_maxima > 0.0,
        )
        pairs = adjacency.pairs
        graph = WeightMatrix.from_edges(
            candidates.face_count,
            pairs[:, 0],
            pairs[:, 1],
            np.full(len(pairs), self.smoothness_weight),
            EdgeDirection.UNDIRECTED,
        )
        expansion = AlphaExpansion(
            max_cycles=self.max_cycles,
            cycle_tolerance=self.cycle_tolerance,
            method=self.maximum_flow_method,
        )
        labeling = expansion.solve(
            graph,
            LabelCosts(
                candidates.faces,
                candidates.views,
                costs,
                candidates.face_count,
                candidates.view_count,
            ),
            candidates.best_views(),
        )
        return np.asarray(labeling.labels, dtype=np.int64)
