from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from array_type import Float64Array, Int64Array

from .brick_level import BrickLevel


def _cell_keys(cells: Int64Array, depth: int) -> Int64Array:
    """Pack cell coordinates of a depth into integers."""
    return (cells[:, 0] << (2 * depth)) | (cells[:, 1] << depth) | cells[:, 2]


@dataclass(frozen=True, eq=False)
class PoissonOctree:
    """
    Adaptive octree of B-spline nodes around the samples, one sparse level per depth.

    Each sample sits at the finest depth, between the full depth and the maximum
    depth, whose cell around it holds at least the given weight of samples. A depth's
    unknown nodes are the 27 nodes whose B-splines reach each sample that sits at that
    depth or finer; down to the full depth, every node of the cube is unknown. The
    node sets nest: the parent of every unknown node is unknown.

    Each sample stands for a patch of surface: a cell of its depth holds about one
    cell face of surface, shared by the samples in the cell in proportion to their
    weights.

    Parameters
    ----------
    levels : tuple[BrickLevel, ...]
        Level of every depth from zero to the maximum depth.
    sample_depths : Int64Array
        Depth of every sample, (P,).
    sample_areas : Float64Array
        Surface area that every sample stands for, in unit cube units, (P,).
    """

    levels: tuple[BrickLevel, ...]
    sample_depths: Int64Array
    sample_areas: Float64Array

    @classmethod
    def build(
        cls,
        points: Float64Array,
        weights: Float64Array,
        max_depth: int,
        full_depth: int,
        samples_per_node: float,
        device: torch.device,
        dtype: torch.dtype,
    ) -> PoissonOctree:
        """
        Build the octree of samples in the unit cube.

        Parameters
        ----------
        points : Float64Array
            Sample positions in [0, 1]^3, (P, 3).
        weights : Float64Array
            Positive sample weights, (P,).
        max_depth : int
            Finest depth; the octree stops at the finest depth that holds a sample.
        full_depth : int
            Depth down to which every node is unknown.
        samples_per_node : float
            Weight of samples a cell needs to hold a sample at its depth.
        device : torch.device
            Device of the levels.
        dtype : torch.dtype
            Floating type of the levels.

        Returns
        -------
        PoissonOctree
            The octree.
        """
        count = len(points)
        depths = np.full(count, full_depth, dtype=np.int64)
        areas = np.zeros(count, dtype=np.float64)
        cells_by_depth: list[Int64Array] = []
        for depth in range(full_depth, max_depth + 1):
            resolution = 1 << depth
            cells = np.clip(np.floor(points * resolution), 0, resolution - 1).astype(
                np.int64
            )
            cells_by_depth.append(cells)
            _, inverse = np.unique(_cell_keys(cells, depth), return_inverse=True)
            cell_weights = np.bincount(inverse, weights=weights)[inverse]
            is_refined = (cell_weights >= samples_per_node) | (depth == full_depth)
            depths = np.where(is_refined, depth, depths)
            areas = np.where(
                is_refined, weights / (resolution**2 * cell_weights), areas
            )

        stencil = np.stack(
            np.meshgrid(*(np.arange(3, dtype=np.int64),) * 3, indexing="ij"), axis=-1
        ).reshape(-1, 3)
        levels: list[BrickLevel] = []
        # Depths that no sample reaches would hold no unknowns.
        deepest = max(full_depth, int(np.max(depths, initial=full_depth)))
        for depth in range(deepest + 1):
            if depth <= full_depth:
                axis = np.arange((1 << depth) + 2, dtype=np.int64)
                nodes = np.stack(
                    np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1
                ).reshape(-1, 3)
            else:
                cells = cells_by_depth[depth - full_depth][depths >= depth]
                _, first = np.unique(_cell_keys(cells, depth), return_index=True)
                # Cell c is reached by nodes c - 1, c, c + 1, shifted to c, c + 1, c + 2.
                dilated = (cells[first][:, None, :] + stencil).reshape(-1, 3)
                _, first = np.unique(_cell_keys(dilated, depth + 2), return_index=True)
                nodes = dilated[first]
            parent = levels[-1] if levels else None
            levels.append(BrickLevel.build(depth, nodes, parent, device, dtype))
        return cls(levels=tuple(levels), sample_depths=depths, sample_areas=areas)

    @property
    def max_depth(self) -> int:
        """Return the finest depth."""
        return len(self.levels) - 1
