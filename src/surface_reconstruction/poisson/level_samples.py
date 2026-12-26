from __future__ import annotations

from dataclasses import dataclass

import torch

from .brick_level import HALO_SIZE, BrickLevel
from .bspline_integrals import BRICK_SIZE


def _bspline(t: torch.Tensor) -> torch.Tensor:
    """Evaluate the centered quadratic B-spline on a tensor."""
    a = torch.abs(t)
    return torch.where(
        a < 0.5, 0.75 - a**2, torch.where(a < 1.5, 0.5 * (1.5 - a) ** 2, 0.0)
    )


_OFFSETS = torch.arange(3, dtype=torch.int64)
_HALO_OFFSETS = (
    _OFFSETS[:, None, None] * HALO_SIZE * HALO_SIZE
    + _OFFSETS[None, :, None] * HALO_SIZE
    + _OFFSETS[None, None, :]
).reshape(-1)


@dataclass(frozen=True, eq=False)
class LevelSamples:
    """
    Points located in the bricks of one level, with their B-spline weights.

    A point in cell c of the depth lies in the support of nodes c - 1, c, and c + 1
    along each axis: 27 B-splines in all. Points whose center node falls outside the
    grid touch no unknown node and are dropped.

    Parameters
    ----------
    level : BrickLevel
        Level of the samples.
    point_index : torch.Tensor
        Index of every kept point among the given points, int64 (K,).
    halo_base : torch.Tensor
        Index in the bricks with halos of the first of the 27 nodes of every kept
        point, int64 (K,).
    weights : torch.Tensor
        B-spline values of the three nodes along each axis, (K, 3, 3).
    node_offsets : torch.Tensor
        Offsets in the bricks with halos from the first node to each of the 27,
        int64 (27,).
    """

    level: BrickLevel
    point_index: torch.Tensor
    halo_base: torch.Tensor
    weights: torch.Tensor
    node_offsets: torch.Tensor

    @classmethod
    def locate(cls, level: BrickLevel, points: torch.Tensor) -> LevelSamples:
        """
        Locate points of the unit cube in the level.

        Parameters
        ----------
        level : BrickLevel
            Level of the samples.
        points : torch.Tensor
            Positions in the unit cube, (P, 3), of the level's floating type.

        Returns
        -------
        LevelSamples
            The points that touch the grid.
        """
        resolution = 1 << level.depth
        scaled = points * resolution
        cells = torch.clamp(torch.floor(scaled), 0, resolution - 1).to(torch.int64)
        fractions = scaled - cells.to(points.dtype)
        centers = cells + 1
        index = level.lookup(centers)
        is_kept = index < level.size
        point_index = torch.nonzero(is_kept).reshape(-1)
        index = index[point_index]
        centers = centers[point_index]
        fractions = fractions[point_index]
        local = centers % BRICK_SIZE
        bricks = torch.div(index, BRICK_SIZE**3, rounding_mode="floor")
        halo_base = (
            ((bricks * HALO_SIZE + local[:, 0] + 1) * HALO_SIZE + local[:, 1] + 1)
            * HALO_SIZE
            + local[:, 2]
            + 1
        )
        nodes = torch.arange(3, dtype=points.dtype, device=points.device)
        weights = _bspline(fractions[:, :, None] + 0.5 - nodes)
        return cls(
            level=level,
            point_index=point_index,
            halo_base=halo_base,
            weights=weights,
            node_offsets=_HALO_OFFSETS.to(points.device),
        )

    def __len__(self) -> int:
        """Return the number of kept points K."""
        return len(self.point_index)

    def _indices_and_weights(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the halo indices and the weights of the 27 nodes, (K, 27) each."""
        indices = self.halo_base[:, None] + self.node_offsets
        w = self.weights
        weights = (
            w[:, 0, :, None, None] * w[:, 1, None, :, None] * w[:, 2, None, None, :]
        )
        return indices, weights.reshape(-1, 27)

    def evaluate(self, halo: torch.Tensor) -> torch.Tensor:
        """
        Evaluate the function of the level's B-splines at the kept points.

        Parameters
        ----------
        halo : torch.Tensor
            Coefficients of every brick with its halo, (B, 12, 12, 12).

        Returns
        -------
        torch.Tensor
            Values with shape (K,).
        """
        indices, weights = self._indices_and_weights()
        return torch.sum(halo.reshape(-1)[indices] * weights, dim=1)

    def splat_squares(self, values: torch.Tensor) -> torch.Tensor:
        """
        Sum point values times the square of each node's B-spline into the nodes.

        Parameters
        ----------
        values : torch.Tensor
            Values of the kept points, (K,).

        Returns
        -------
        torch.Tensor
            Sums with shape (B * 512,): the diagonal of the point operator that
            :meth:`evaluate` and :meth:`splat` compose.
        """
        indices, weights = self._indices_and_weights()
        owners = self.level.halo_index[indices].reshape(-1)
        size = self.level.size
        accumulated = torch.zeros(size + 1, dtype=weights.dtype, device=weights.device)
        _ = accumulated.index_add_(
            0, owners, (weights**2 * values[:, None]).reshape(-1)
        )
        return accumulated[:size]

    def splat(self, values: torch.Tensor) -> torch.Tensor:
        """
        Sum point values times each node's B-spline into the nodes.

        Parameters
        ----------
        values : torch.Tensor
            Values of the kept points, (K,) or (K, C).

        Returns
        -------
        torch.Tensor
            Sums with shape (B * 512,) or (C, B * 512).
        """
        indices, weights = self._indices_and_weights()
        owners = self.level.halo_index[indices].reshape(-1)
        size = self.level.size
        if values.ndim == 1:
            accumulated = torch.zeros(
                size + 1, dtype=weights.dtype, device=weights.device
            )
            _ = accumulated.index_add_(
                0, owners, (weights * values[:, None]).reshape(-1)
            )
            return accumulated[:size]
        channels = values.shape[1]
        accumulated = torch.zeros(
            (size + 1, channels), dtype=weights.dtype, device=weights.device
        )
        contributions = weights[:, :, None] * values[:, None, :]
        _ = accumulated.index_add_(0, owners, contributions.reshape(-1, channels))
        return accumulated[:size].T.contiguous()
