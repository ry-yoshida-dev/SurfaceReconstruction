from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True, eq=False)
class VisibilityCapacities:
    """
    Free-space evidence of lines of sight, as capacities of the cut graph.

    Beyond each convex hull facet lies an infinite cell, the unbounded region that the
    facet faces.

    Parameters
    ----------
    incoming : torch.Tensor
        Capacity of the edge into each tetrahedron across each facet, from the
        neighbor or the infinite cell across it, (T, 4).
    cameras : torch.Tensor
        Capacity from the outside to each tetrahedron that contains a camera, (T,).
    beyond_hull : torch.Tensor
        Capacity from the outside to the infinite cell across each hull facet, (T, 4).
    """

    incoming: torch.Tensor
    cameras: torch.Tensor
    beyond_hull: torch.Tensor
