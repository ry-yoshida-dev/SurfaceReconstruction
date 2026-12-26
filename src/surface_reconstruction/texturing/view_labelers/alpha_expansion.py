from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import Float64Array, Int64Array
from graph_analysis.algorithms import MaximumFlowMethod

from ...mesh.face_adjacency import FaceAdjacency
from ...minimum_cut import MinimumCut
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
    a whole cycle lowers it by less than the tolerance.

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
        costs = 1.0 - np.divide(
            candidates.scores,
            maxima[candidates.faces],
            out=np.ones(len(candidates.scores)),
            where=maxima[candidates.faces] > 0.0,
        )
        labels = candidates.best_views()
        current = np.zeros(candidates.face_count, dtype=np.float64)
        has_label = labels >= 0
        current[has_label] = self._costs_of(candidates, costs, labels)[has_label]
        by_view = np.argsort(candidates.views, kind="stable")
        starts = np.searchsorted(
            candidates.views[by_view], np.arange(candidates.view_count + 1)
        )
        energy = self._energy(current, labels, adjacency)
        view_count = candidates.view_count
        # Views tried in a row without a move: once all fail, labels are final.
        failures = 0
        for _ in range(self.max_cycles):
            cycle_start = energy
            for view in range(view_count):
                if failures >= view_count:
                    break
                failures += 1
                chosen = by_view[starts[view] : starts[view + 1]]
                moved = self._expand(
                    view,
                    candidates.faces[chosen],
                    costs[chosen],
                    labels,
                    current,
                    adjacency,
                )
                if moved is None:
                    continue
                new_labels, new_current = moved
                new_energy = self._energy(new_current, new_labels, adjacency)
                # Only a decrease beyond rounding counts as a move.
                if new_energy < energy - 1e-12 * max(abs(energy), 1.0):
                    labels, current, energy = new_labels, new_current, new_energy
                    failures = 0
            is_converged = cycle_start - energy <= self.cycle_tolerance * abs(
                cycle_start
            )
            if failures >= view_count or is_converged:
                break
        return labels

    @staticmethod
    def _costs_of(
        candidates: ViewCandidates, costs: Float64Array, labels: Int64Array
    ) -> Float64Array:
        """Return the data cost of every face under its label; 0 if unlabeled."""
        result = np.zeros(candidates.face_count, dtype=np.float64)
        is_chosen = np.equal(candidates.views, labels[candidates.faces])
        result[candidates.faces[is_chosen]] = costs[is_chosen]
        return result

    def _energy(
        self, current: Float64Array, labels: Int64Array, adjacency: FaceAdjacency
    ) -> float:
        """Return the data costs plus the seams times the smoothness weight."""
        first, second = adjacency.pairs[:, 0], adjacency.pairs[:, 1]
        seams = int(np.count_nonzero(np.not_equal(labels[first], labels[second])))
        return float(np.sum(current)) + self.smoothness_weight * seams

    def _expand(
        self,
        view: int,
        faces: Int64Array,
        costs: Float64Array,
        labels: Int64Array,
        current: Float64Array,
        adjacency: FaceAdjacency,
    ) -> tuple[Int64Array, Float64Array] | None:
        """
        Return the labels and costs after the best expansion of a view, if any.

        A face that may switch has x = 1 if it does. The Potts term of two faces is
        E(x_i, x_j) = A + (C - A) x_i + (D - C) x_j + (B + C - A - D)(1 - x_i) x_j
        with A, B, C, D its values at (0, 0), (0, 1), (1, 0), (1, 1); the last term
        is an edge i -> j that the cut pays when i keeps and j switches.
        """
        is_variable = np.not_equal(labels[faces], view)
        faces, costs = faces[is_variable], costs[is_variable]
        count = len(faces)
        if count == 0:
            return None
        node = np.full(len(labels), -1, dtype=np.int64)
        node[faces] = np.arange(count, dtype=np.int64)
        keep_costs = current[faces].copy()
        switch_costs = costs.copy()
        weight = self.smoothness_weight
        first, second = adjacency.pairs[:, 0], adjacency.pairs[:, 1]
        first_node, second_node = node[first], node[second]
        # Pairs with one variable face are unary terms of that face.
        for variable, fixed, variable_node, fixed_node in (
            (first, second, first_node, second_node),
            (second, first, second_node, first_node),
        ):
            is_single = (variable_node >= 0) & (fixed_node < 0)
            nodes = variable_node[is_single]
            fixed_labels = labels[fixed[is_single]]
            keep_costs += weight * np.bincount(
                nodes,
                np.not_equal(labels[variable[is_single]], fixed_labels),
                minlength=count,
            )
            switch_costs += weight * np.bincount(
                nodes, np.not_equal(view, fixed_labels), minlength=count
            )
        is_both = (first_node >= 0) & (second_node >= 0)
        i, j = first_node[is_both], second_node[is_both]
        a = weight * np.not_equal(labels[first[is_both]], labels[second[is_both]])
        switch_costs += np.bincount(i, weight - a, minlength=count)
        switch_costs -= weight * np.bincount(j, minlength=count)
        capacities = 2.0 * weight - a
        lowest = np.minimum(keep_costs, switch_costs)
        switch_costs -= lowest
        keep_costs -= lowest
        if not (np.any(switch_costs > 0.0) or np.any(keep_costs > 0.0)):
            return None
        keeps = MinimumCut(self.maximum_flow_method).source_side(
            count, i, j, capacities, switch_costs, keep_costs
        )
        switched = faces[~keeps]
        if len(switched) == 0:
            return None
        new_labels = labels.copy()
        new_labels[switched] = view
        new_current = current.copy()
        new_current[switched] = costs[~keeps]
        return new_labels, new_current
