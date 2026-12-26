from __future__ import annotations

import torch

from .brick_level import HALO, BrickLevel
from .bspline_integrals import BRICK_SIZE, STENCIL_WIDTH


def _apply(values: torch.Tensor, table: torch.Tensor, axis: int) -> torch.Tensor:
    """
    Apply a one-dimensional table along one axis of bricks with halos.

    Parameters
    ----------
    values : torch.Tensor
        Values with shape (B, X, Y, Z), with 12 entries along the axis.
    table : torch.Tensor
        Table rows of the nodes of every brick along the axis, (B, 8, 5).
    axis : int
        Axis 1, 2, or 3 of the values.

    Returns
    -------
    torch.Tensor
        Values with 8 entries along the axis: the halo is consumed.
    """
    shape = [table.shape[0], 1, 1, 1]
    shape[axis] = BRICK_SIZE
    result = torch.zeros(())
    for k in range(STENCIL_WIDTH):
        term = table[:, :, k].reshape(shape) * values.narrow(axis, k, BRICK_SIZE)
        result = term if k == 0 else result + term
    return result


class LevelStencil:
    """
    Separable integral operators between the B-splines of one level.

    With tensor-product B-splines, an integral of a product of B-splines and their
    derivatives is the product of one-dimensional integrals along the axes.

    Parameters
    ----------
    level : BrickLevel
        Level of the operators.
    """

    def __init__(self, level: BrickLevel) -> None:
        """Store the level."""
        self.level: BrickLevel = level

    def divergence(self, halos: torch.Tensor) -> torch.Tensor:
        """
        Integrate the gradient of each node's B-spline against a vector field.

        Parameters
        ----------
        halos : torch.Tensor
            Coefficients of the three components of the field in the B-splines of
            the level, every brick with its halo, (3, B, 12, 12, 12).

        Returns
        -------
        torch.Tensor
            Integrals with shape (B * 512,).
        """
        mass, gradient = self.level.mass, self.level.gradient
        x = _apply(_apply(_apply(halos[0], gradient[0], 1), mass[1], 2), mass[2], 3)
        y = _apply(_apply(_apply(halos[1], mass[0], 1), gradient[1], 2), mass[2], 3)
        z = _apply(_apply(_apply(halos[2], mass[0], 1), mass[1], 2), gradient[2], 3)
        return (x + y + z).reshape(-1)

    def laplacian_diagonal(self) -> torch.Tensor:
        """
        Return the diagonal of the stiffness matrix at the unknown nodes.

        Returns
        -------
        torch.Tensor
            Diagonal entries with shape (N,).
        """
        mass = self.level.unknown_mass[:, :, HALO]
        stiffness = self.level.unknown_stiffness[:, :, HALO]
        return (
            stiffness[0] * mass[1] * mass[2]
            + mass[0] * stiffness[1] * mass[2]
            + mass[0] * mass[1] * stiffness[2]
        )
