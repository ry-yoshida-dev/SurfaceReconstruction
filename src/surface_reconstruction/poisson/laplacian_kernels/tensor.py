from __future__ import annotations

from dataclasses import dataclass
from typing import override

import torch

from ..brick_level import HALO, HALO_SIZE, BrickLevel
from ..bspline_integrals import STENCIL_WIDTH
from ..laplacian_kernel import LaplacianKernel


def _neighbor_offsets(device: torch.device) -> torch.Tensor:
    """Return the halo index offsets of the 5^3 neighbors of a node, (125,)."""
    steps = torch.arange(STENCIL_WIDTH, dtype=torch.int64, device=device) - HALO
    return (
        steps[:, None, None] * HALO_SIZE * HALO_SIZE
        + steps[None, :, None] * HALO_SIZE
        + steps[None, None, :]
    ).reshape(-1)


@dataclass(frozen=True)
class TensorLaplacianKernel(LaplacianKernel):
    """
    The stiffness matrix with tensor operations, on any device.

    The 5^3 neighbors of a chunk of unknown nodes are gathered and contracted with
    the separable weights axis by axis.

    Parameters
    ----------
    chunk_size : int, default 2**16
        Unknown nodes per chunk; each gathers 125 values.
    """

    chunk_size: int = 2**16

    @override
    def apply(self, level: BrickLevel, halo: torch.Tensor) -> torch.Tensor:
        """
        Return the stiffness matrix times the coefficients at the unknown nodes.

        See :meth:`LaplacianKernel.apply`.
        """
        flat = halo.reshape(-1)
        offsets = _neighbor_offsets(flat.device)
        mass, stiffness = level.unknown_mass, level.unknown_stiffness
        chunks: list[torch.Tensor] = []
        for start in range(0, level.unknown_count, self.chunk_size):
            stop = min(start + self.chunk_size, level.unknown_count)
            centers = level.unknown_halo_index[start:stop]
            gathered = flat[centers[:, None] + offsets].view(
                -1, STENCIL_WIDTH, STENCIL_WIDTH, STENCIL_WIDTH
            )
            mx, my, mz = mass[0, start:stop], mass[1, start:stop], mass[2, start:stop]
            dx, dy, dz = (
                stiffness[0, start:stop],
                stiffness[1, start:stop],
                stiffness[2, start:stop],
            )
            along_mass = torch.sum(gathered * mz[:, None, None, :], dim=3)
            along_stiffness = torch.sum(gathered * dz[:, None, None, :], dim=3)
            weights_mass = (
                dx[:, :, None] * my[:, None, :] + mx[:, :, None] * dy[:, None, :]
            )
            weights_stiffness = mx[:, :, None] * my[:, None, :]
            chunks.append(
                torch.sum(
                    weights_mass * along_mass + weights_stiffness * along_stiffness,
                    dim=(1, 2),
                )
            )
        if not chunks:
            return torch.zeros(0, dtype=halo.dtype, device=halo.device)
        return torch.cat(chunks)
