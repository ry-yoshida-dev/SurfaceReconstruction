from __future__ import annotations

from dataclasses import dataclass, replace

import torch

from .brick_level import HALO, HALO_SIZE, BrickLevel
from .bspline_integrals import BRICK_SIZE
from .quadratic_bspline import quadratic_bspline_tensor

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
    grid touch no unknown node and are dropped. The nodes and weights are computed
    once, since the solver evaluates and splats the same points many times.

    Parameters
    ----------
    level : BrickLevel
        Level of the samples.
    point_index : torch.Tensor
        Index of every kept point among the given points, int64 (K,).
    nodes : torch.Tensor
        Index into the padded coefficient vector of the 27 nodes of every kept
        point, int64 (K, 27); nodes outside the grid hold the sentinel.
    weights : torch.Tensor
        B-spline values of the 27 nodes at every kept point, (K, 27).
    """

    level: BrickLevel
    point_index: torch.Tensor
    nodes: torch.Tensor
    weights: torch.Tensor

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
        point_index = torch.nonzero(index < level.size).reshape(-1)
        index = index[point_index]
        local = centers[point_index] % BRICK_SIZE + HALO - 1
        bricks = torch.div(index, BRICK_SIZE**3, rounding_mode="floor")
        halo_base = (
            (bricks * HALO_SIZE + local[:, 0]) * HALO_SIZE + local[:, 1]
        ) * HALO_SIZE + local[:, 2]
        offsets = _HALO_OFFSETS.to(points.device)
        nodes = level.halo_index[halo_base[:, None] + offsets]
        steps = torch.arange(3, dtype=points.dtype, device=points.device)
        w = quadratic_bspline_tensor(fractions[point_index][:, :, None] + 0.5 - steps)
        weights = (
            w[:, 0, :, None, None] * w[:, 1, None, :, None] * w[:, 2, None, None, :]
        )
        return cls(
            level=level,
            point_index=point_index,
            nodes=nodes,
            weights=weights.reshape(-1, 27),
        )

    def __len__(self) -> int:
        """Return the number of kept points K."""
        return len(self.point_index)

    def touching(self, is_node: torch.Tensor) -> LevelSamples:
        """
        Keep the points whose B-splines reach at least one of the given nodes.

        Parameters
        ----------
        is_node : torch.Tensor
            Whether each node of the level counts, bool (B * 512,).

        Returns
        -------
        LevelSamples
            The points that reach a counted node.
        """
        is_padded = torch.nn.functional.pad(is_node, (0, 1))
        kept = torch.nonzero(torch.any(is_padded[self.nodes], dim=1)).reshape(-1)
        return replace(
            self,
            point_index=self.point_index[kept],
            nodes=self.nodes[kept],
            weights=self.weights[kept],
        )

    def evaluate(self, values: torch.Tensor) -> torch.Tensor:
        """
        Evaluate the function of the level's B-splines at the kept points.

        Parameters
        ----------
        values : torch.Tensor
            Coefficient vector of the level, (B * 512,).

        Returns
        -------
        torch.Tensor
            Values with shape (K,).
        """
        return self.evaluate_padded(self.level.pad(values))

    def evaluate_padded(self, padded: torch.Tensor) -> torch.Tensor:
        """
        Evaluate the function at the kept points from an already padded vector.

        Parameters
        ----------
        padded : torch.Tensor
            Coefficient vector of the level with its trailing zero, (B * 512 + 1,).

        Returns
        -------
        torch.Tensor
            Values with shape (K,).
        """
        return torch.sum(padded[self.nodes] * self.weights, dim=1)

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
        return self._accumulate(self.weights**2 * values[:, None])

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
        if values.ndim == 1:
            return self._accumulate(self.weights * values[:, None])
        return self._accumulate(self.weights[:, :, None] * values[:, None, :])

    def _accumulate(self, contributions: torch.Tensor) -> torch.Tensor:
        """
        Sum contributions of the 27 nodes of every point into the nodes.

        Parameters
        ----------
        contributions : torch.Tensor
            Contributions with shape (K, 27) or (K, 27, C).

        Returns
        -------
        torch.Tensor
            Sums with shape (B * 512,) or (C, B * 512).
        """
        size = self.level.size
        trailing = contributions.shape[2:]
        accumulated = torch.zeros(
            (size + 1, *trailing),
            dtype=contributions.dtype,
            device=contributions.device,
        )
        _ = accumulated.index_add_(
            0, self.nodes.reshape(-1), contributions.reshape(-1, *trailing)
        )
        if contributions.ndim == 2:
            return accumulated[:size]
        return accumulated[:size].T.contiguous()
