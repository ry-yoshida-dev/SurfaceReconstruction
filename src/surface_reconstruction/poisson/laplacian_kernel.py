from __future__ import annotations

from abc import ABC, abstractmethod

import torch

from .brick_level import BrickLevel


class LaplacianKernel(ABC):
    """
    Stiffness matrix of a level applied at its unknown nodes.

    The stiffness between nodes n and m is the integral of the dot product of the
    gradients of their B-splines. With tensor-product B-splines it is the sum over
    the axes of the stiffness along that axis times the masses along the other two,
    so each unknown node sums its 5^3 neighbors with separable weights.
    """

    @abstractmethod
    def apply(self, level: BrickLevel, halo: torch.Tensor) -> torch.Tensor:
        """
        Return the stiffness matrix times the coefficients at the unknown nodes.

        Parameters
        ----------
        level : BrickLevel
            Level of the coefficients.
        halo : torch.Tensor
            Coefficients of every brick with its halo, (B, 12, 12, 12).

        Returns
        -------
        torch.Tensor
            Products at the unknown nodes, (N,).
        """
