from __future__ import annotations

from abc import ABC, abstractmethod

import torch

from .visibility_capacities import VisibilityCapacities
from .walk_geometry import WalkGeometry


class RayWalker(ABC):
    """
    Walks of segments from vertices through a tetrahedralization, facet by facet.

    A segment starts at a vertex v, in a start tetrahedron around it, and runs to
    v + s d for s from 0 to 1. It leaves each tetrahedron through the facet that it
    crosses first, never back through the facet it entered by and never at an s
    before the one it entered at, and enters the neighbor across it, until it ends
    inside a tetrahedron or leaves the convex hull into an infinite cell. A facet
    through v is crossed where the segment is, exactly; of facets crossed at the
    same s, the segment leaves through the one it heads out of most steeply. So a
    segment that leaves its start tetrahedron at v turns around v into the
    tetrahedron that it enters. Implementations may differ by rounding where the
    geometry is nearly degenerate.
    """

    @abstractmethod
    def free_space(
        self,
        geometry: WalkGeometry,
        vertices: torch.Tensor,
        starts: torch.Tensor,
        directions: torch.Tensor,
        weights: torch.Tensor,
        sigmas: torch.Tensor,
    ) -> VisibilityCapacities:
        """
        Accumulate the free-space evidence of lines of sight.

        Each segment runs from a point towards the camera that saw it, the reverse of
        the line of sight. Every facet it crosses gets its weight times
        1 - exp(-s^2 / (2 sigma^2)) on the edge from the cell on the camera side into
        the tetrahedron on the point side, where s is the distance from the point to
        the crossing; so facets close to the point, where the surface may pass, cost
        less. The cell where the segment ends, the camera's tetrahedron or the
        infinite cell it leaves the hull into, gets the whole weight from the outside;
        a segment that does not end within the step limit gives none.

        Parameters
        ----------
        geometry : WalkGeometry
            Tetrahedralization to walk.
        vertices : torch.Tensor
            Point of each segment, a vertex, int64 (R,).
        starts : torch.Tensor
            Tetrahedron around the vertex in which each segment starts, int64 (R,).
        directions : torch.Tensor
            Camera center minus point, (R, 3).
        weights : torch.Tensor
            Weight of each line of sight, (R,).
        sigmas : torch.Tensor
            Distance scale of each point, (R,), positive.

        Returns
        -------
        VisibilityCapacities
            The accumulated capacities.
        """

    @abstractmethod
    def end_cells(
        self,
        geometry: WalkGeometry,
        vertices: torch.Tensor,
        starts: torch.Tensor,
        directions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Return the cell in which each segment ends.

        Parameters
        ----------
        geometry : WalkGeometry
            Tetrahedralization to walk.
        vertices : torch.Tensor
            Start of each segment, a vertex, int64 (R,).
        starts : torch.Tensor
            Tetrahedron around the vertex in which each segment starts, int64 (R,).
        directions : torch.Tensor
            End minus start of each segment, (R, 3).

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            Last tetrahedron of each segment, int64 (R,), and the hull facet of it
            through which the segment left into an infinite cell, int64 (R,), or -1
            if it ends inside the tetrahedron, or -2 if it did not end within the
            walker's step limit.
        """
