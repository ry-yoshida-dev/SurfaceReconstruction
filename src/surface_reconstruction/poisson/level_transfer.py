from __future__ import annotations

import torch

from .brick_level import PARENT_SIZE, BrickLevel
from .bspline_integrals import BRICK_SIZE
from .quadratic_bspline import REFINEMENT_WEIGHTS


def _refinement_matrix(dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """
    Return the weights from the five coarser nodes to the eight nodes of a brick.

    Node 8b + l of a brick refines from coarser node 4b + m with the weight of
    offset l - 2m + 2, when that offset is one of the four two-scale weights.

    Returns
    -------
    torch.Tensor
        Matrix with shape (8, 5).
    """
    matrix = torch.zeros((BRICK_SIZE, PARENT_SIZE), dtype=dtype, device=device)
    for local in range(BRICK_SIZE):
        for parent in range(PARENT_SIZE):
            offset = local - 2 * parent + 2
            if 0 <= offset < len(REFINEMENT_WEIGHTS):
                matrix[local, parent] = REFINEMENT_WEIGHTS[offset]
    return matrix


class LevelTransfer:
    """
    Two-scale transfers between a level and the next coarser one.

    Prolongation writes a function of the coarser B-splines in the B-splines of the
    level, exactly, since every coarser B-spline is a sum of four finer ones along each
    axis. Restriction is its transpose: it sums integrals against the finer B-splines
    into integrals against the coarser ones.

    Parameters
    ----------
    level : BrickLevel
        Finer level, which knows its coarser nodes.

    Raises
    ------
    ValueError
        If the level has no coarser level.
    """

    def __init__(self, level: BrickLevel) -> None:
        """Store the level and the refinement weights."""
        if level.parent_index is None:
            raise ValueError("Invalid level: depth zero has no coarser level.")
        self.level: BrickLevel = level
        self.parent_index: torch.Tensor = level.parent_index
        self.matrix: torch.Tensor = _refinement_matrix(
            level.mass.dtype, level.mass.device
        )

    def prolong(self, parent_values: torch.Tensor) -> torch.Tensor:
        """
        Write a function of the coarser level in the B-splines of the level.

        Parameters
        ----------
        parent_values : torch.Tensor
            Coefficients in the coarser level, (B' * 512,).

        Returns
        -------
        torch.Tensor
            Coefficients in the level, (B * 512,); exact at every node whose coarser
            nodes lie in the coarser grid.
        """
        blocks = torch.nn.functional.pad(parent_values, (0, 1))[self.parent_index]
        blocks = blocks.view(-1, PARENT_SIZE, PARENT_SIZE, PARENT_SIZE)
        m = self.matrix
        result = torch.einsum("lm,bmyz->blyz", m, blocks)
        result = torch.einsum("lm,bxmz->bxlz", m, result)
        result = torch.einsum("lm,bxym->bxyl", m, result)
        return result.reshape(-1)

    def restrict(self, values: torch.Tensor, parent_size: int) -> torch.Tensor:
        """
        Sum integrals against the B-splines of the level into the coarser level.

        Parameters
        ----------
        values : torch.Tensor
            Integrals against the B-splines of the level, (B * 512,).
        parent_size : int
            Length of a coefficient vector of the coarser level.

        Returns
        -------
        torch.Tensor
            Integrals against the coarser B-splines, (parent_size,).
        """
        bricks = values.view(-1, BRICK_SIZE, BRICK_SIZE, BRICK_SIZE)
        m = self.matrix
        result = torch.einsum("lm,blyz->bmyz", m, bricks)
        result = torch.einsum("lm,bxlz->bxmz", m, result)
        result = torch.einsum("lm,bxyl->bxym", m, result)
        accumulated = torch.zeros(
            parent_size + 1, dtype=values.dtype, device=values.device
        )
        _ = accumulated.index_add_(0, self.parent_index, result.reshape(-1))
        return accumulated[:parent_size]
