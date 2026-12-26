from __future__ import annotations

from dataclasses import dataclass
from typing import override

import torch

from ..ray_walker import RayWalker
from ..visibility_capacities import VisibilityCapacities
from ..walk_geometry import WalkGeometry


@dataclass(frozen=True)
class TensorRayWalker(RayWalker):
    """
    Ray walks in lockstep with tensor operations, on any device.

    Every step moves all unfinished segments across one facet; finished segments
    drop out.

    Parameters
    ----------
    max_steps : int, default 1_000_000
        Most facets that one segment may cross, a guard against cycles that rounding
        could cause.
    """

    max_steps: int = 1_000_000

    def _walk(
        self,
        geometry: WalkGeometry,
        vertices: torch.Tensor,
        starts: torch.Tensor,
        directions: torch.Tensor,
        weights: torch.Tensor | None,
        sigmas: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, VisibilityCapacities]:
        """
        Walk segments, accumulating capacities when weights are given.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor, VisibilityCapacities]
            Last tetrahedra (R,), exit hull facets (R,), and the capacities.
        """
        count = geometry.tetrahedron_count
        dtype = geometry.planes.dtype
        device = geometry.planes.device
        incoming = torch.zeros(count * 4, dtype=dtype, device=device)
        cameras = torch.zeros(count, dtype=dtype, device=device)
        beyond_hull = torch.zeros(count * 4, dtype=dtype, device=device)
        exits = torch.full_like(starts, -1)
        active = torch.arange(len(starts), device=device)
        current = starts.clone()
        lengths = torch.sqrt(torch.sum(directions**2, dim=1))
        for _ in range(self.max_steps):
            if len(active) == 0:
                break
            tetrahedra = current[active]
            planes = geometry.planes[tetrahedra]
            normals, offsets = planes[:, :, :3], planes[:, :, 3]
            vertex, direction = vertices[active], directions[active]
            origin = geometry.points[vertex]
            speeds = torch.sum(normals * direction[:, None, :], dim=2)
            distances = offsets - torch.sum(normals * origin[:, None, :], dim=2)
            # Facet k passes through the vertex when it is a corner other than k.
            is_corner = torch.eq(geometry.tetrahedra[tetrahedra], vertex[:, None])
            is_through = torch.any(is_corner, dim=1, keepdim=True) & ~is_corner
            # Facets the segment heads out of, and when it crosses their planes; of
            # those crossed first, the steepest.
            crossings = torch.where(
                speeds > 0.0,
                torch.where(is_through, 0.0, torch.clamp(distances / speeds, min=0.0)),
                torch.inf,
            )
            leaving = torch.amin(crossings, dim=1)
            facets = torch.argmax(
                torch.where(crossings == leaving[:, None], speeds, -torch.inf), dim=1
            )
            is_inside = leaving >= 1.0
            neighbors = geometry.neighbors[tetrahedra, facets]
            is_left = ~is_inside & (neighbors < 0)
            slots = tetrahedra * 4 + facets
            if weights is not None and sigmas is not None:
                weight, sigma = weights[active], sigmas[active]
                along = leaving * lengths[active]
                crossing_weight = weight * (
                    1.0 - torch.exp(-0.5 * (along / sigma) ** 2)
                )
                is_crossed = ~is_inside
                _ = incoming.index_add_(
                    0, slots[is_crossed], crossing_weight[is_crossed]
                )
                _ = cameras.index_add_(0, tetrahedra[is_inside], weight[is_inside])
                _ = beyond_hull.index_add_(0, slots[is_left], weight[is_left])
            exits[active[is_left]] = facets[is_left]
            is_moving = ~is_inside & ~is_left
            current[active[is_moving]] = neighbors[is_moving]
            active = active[is_moving]
        capacities = VisibilityCapacities(
            incoming=incoming.view(count, 4),
            cameras=cameras,
            beyond_hull=beyond_hull.view(count, 4),
        )
        return current, exits, capacities

    @override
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

        See :meth:`RayWalker.free_space`.
        """
        _, _, capacities = self._walk(
            geometry, vertices, starts, directions, weights, sigmas
        )
        return capacities

    @override
    def end_cells(
        self,
        geometry: WalkGeometry,
        vertices: torch.Tensor,
        starts: torch.Tensor,
        directions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Return the cell in which each segment ends.

        See :meth:`RayWalker.end_cells`.
        """
        last, exits, _ = self._walk(geometry, vertices, starts, directions, None, None)
        return last, exits
