from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, Int64Array


def _all(conditions: list[BoolArray]) -> BoolArray:
    """Return where all conditions hold."""
    result = conditions[0]
    for condition in conditions[1:]:
        result = np.logical_and(result, condition)
    return result


@dataclass(frozen=True)
class IndependentCollapseSelector:
    """
    Select edges that collapse at once without touching each other's faces.

    Collapsing an edge changes the faces around its two vertices, which involve only
    their neighbors. An edge is taken when it ranks first among all candidate edges
    with a vertex in the closed neighborhood of either of its vertices: then no two
    taken edges have a vertex in each other's neighborhoods, and collapsing them
    together equals collapsing them one after another. Of the cheapest edges, many
    are taken in each round.
    """

    def select(
        self, edges: Int64Array, ranks: Int64Array, vertex_count: int
    ) -> BoolArray:
        """
        Return the edges to collapse together.

        Parameters
        ----------
        edges : Int64Array
            Vertices of every edge, (E, 2).
        ranks : Int64Array
            Distinct rank of every candidate edge, lower first, (E,); edges that are
            not candidates rank at the number of edges or above.
        vertex_count : int
            Number of vertices V.

        Returns
        -------
        BoolArray
            Whether each edge is taken, (E,).
        """
        count = len(edges)
        if count == 0:
            return np.zeros(0, dtype=np.bool_)
        first, second = edges[:, 0], edges[:, 1]
        # The best rank at each vertex, then over its closed neighborhood.
        best = np.full(vertex_count, count, dtype=np.int64)
        np.minimum.at(best, first, ranks)
        np.minimum.at(best, second, ranks)
        around = best.copy()
        np.minimum.at(around, first, best[second])
        np.minimum.at(around, second, best[first])
        return _all(
            [
                np.less(ranks, count),
                np.equal(ranks, around[first]),
                np.equal(ranks, around[second]),
            ]
        )
