from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, Float64Array, Int64Array
from graph_analysis import Graph
from graph_analysis.algorithms import MaximumFlowMethod, MaximumFlowSolver

_FLOW_LIMIT = 2**30
"""Largest total flow after scaling; an edge and its reverse stay within 32 bits."""


@dataclass(frozen=True)
class MinimumCut:
    """
    Minimum s-t cut of a graph with nonnegative real capacities.

    Capacities are scaled to integers, with the largest possible flow at 2^30, for
    the exact integer maximum flow of GraphAnalysis. Every edge between nodes keeps
    at least one unit, a negligible capacity that keeps the graph connected where
    capacities vanish. The cut is the one with the smallest source side: the nodes
    that the source still reaches in the residual graph.

    Parameters
    ----------
    method : MaximumFlowMethod, default MaximumFlowMethod.DINIC
        Maximum flow algorithm.
    """

    method: MaximumFlowMethod = MaximumFlowMethod.DINIC

    def source_side(
        self,
        node_count: int,
        edge_sources: Int64Array,
        edge_targets: Int64Array,
        edge_capacities: Float64Array,
        source_capacities: Float64Array,
        sink_capacities: Float64Array,
    ) -> BoolArray:
        """
        Return which nodes stay with the source in a minimum cut.

        Parameters
        ----------
        node_count : int
            Number of nodes, besides the source and the sink.
        edge_sources : Int64Array
            First node of every edge, (E,).
        edge_targets : Int64Array
            Second node of every edge, (E,).
        edge_capacities : Float64Array
            Capacity of every edge, (E,), nonnegative; repeated edges add up.
        source_capacities : Float64Array
            Capacity from the source to every node, (node_count,).
        sink_capacities : Float64Array
            Capacity from every node to the sink, (node_count,).

        Returns
        -------
        BoolArray
            Whether each node is on the source side, (node_count,).

        Raises
        ------
        ValueError
            If the source and sink capacities are all zero or not finite.
        """
        total = max(float(np.sum(source_capacities)), float(np.sum(sink_capacities)))
        if not (np.isfinite(total) and total > 0.0):
            raise ValueError("Invalid capacities: the terminals need finite capacity.")
        source, sink = node_count, node_count + 1
        nodes = np.arange(node_count, dtype=np.int64)
        scale = _FLOW_LIMIT / total
        edges = np.maximum(np.rint(edge_capacities * scale), 1.0)
        terminals = np.rint(
            np.concatenate([source_capacities, sink_capacities]) * scale
        )
        capacities = np.minimum(np.concatenate([edges, terminals]), _FLOW_LIMIT - 1)
        rows = np.concatenate([edge_sources, np.full(node_count, source), nodes])
        columns = np.concatenate([edge_targets, nodes, np.full(node_count, sink)])
        is_used = capacities > 0.0
        graph = Graph.from_edges(
            node_count + 2, rows[is_used], columns[is_used], capacities[is_used]
        )
        flow = MaximumFlowSolver(self.method).solve(graph, source, sink)
        return flow.is_source_side[:node_count]
