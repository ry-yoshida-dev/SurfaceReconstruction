from __future__ import annotations

import torch

from .brick_level import BrickLevel
from .laplacian_kernel import LaplacianKernel
from .level_samples import LevelSamples
from .level_stencil import LevelStencil


class LevelSystem:
    """
    Normal equations of the screened Poisson energy for the unknown nodes of a level.

    The energy is the integral of the squared difference between the gradient of the
    indicator function and the vector field of the normals, plus the screening weight
    times the sum over the samples of their area times the squared function value.
    Its matrix is the stiffness matrix plus the screening term between the unknown
    nodes; vectors of the system hold one value per unknown node.

    Parameters
    ----------
    level : BrickLevel
        Level of the unknowns.
    samples : LevelSamples
        Samples located in the level; only those that reach an unknown node matter.
    screening : torch.Tensor
        Screening weight times the area of every located sample, (K,).
    kernel : LaplacianKernel
        Implementation of the stiffness matrix.
    """

    def __init__(
        self,
        level: BrickLevel,
        samples: LevelSamples,
        screening: torch.Tensor,
        kernel: LaplacianKernel,
    ) -> None:
        """Store the level, the samples, the screening, and the kernel."""
        self.level: BrickLevel = level
        self.samples: LevelSamples = samples
        self.screening: torch.Tensor = screening
        self.kernel: LaplacianKernel = kernel

    def energy_gradient(self, values: torch.Tensor) -> torch.Tensor:
        """
        Apply the matrix of the whole level to a coefficient vector.

        Parameters
        ----------
        values : torch.Tensor
            Coefficients of any nodes of the level, (B * 512,).

        Returns
        -------
        torch.Tensor
            Stiffness plus screening times the coefficients at the unknown nodes,
            (N,).
        """
        halo = self.level.halo(values)
        values_at_samples = self.samples.evaluate(values)
        screened = self.samples.splat(self.screening * values_at_samples)
        return self.kernel.apply(self.level, halo) + screened[self.level.unknown_index]

    def apply(self, unknowns: torch.Tensor) -> torch.Tensor:
        """
        Apply the matrix to values of the unknown nodes.

        Parameters
        ----------
        unknowns : torch.Tensor
            Values of the unknown nodes, (N,).

        Returns
        -------
        torch.Tensor
            The product, (N,).
        """
        return self.energy_gradient(self.level.expand(unknowns))

    def diagonal(self) -> torch.Tensor:
        """
        Return the diagonal of the matrix.

        Returns
        -------
        torch.Tensor
            Diagonal with shape (N,), positive.
        """
        screened = self.samples.splat_squares(self.screening)
        diagonal = (
            LevelStencil(self.level).laplacian_diagonal()
            + screened[self.level.unknown_index]
        )
        return torch.where(diagonal > 0.0, diagonal, 1.0)
