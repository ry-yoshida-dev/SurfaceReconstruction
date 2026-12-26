from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from importlib import resources
from typing import cast, override

import torch

from ..brick_level import BrickLevel
from ..laplacian_kernel import LaplacianKernel


@cache
def _kernel() -> Callable[..., None]:
    # Compiled once per process, on first use.
    source = resources.files(__package__).joinpath("laplacian.metal").read_text()
    library = cast(object, torch.mps.compile_shader(source))
    return cast(Callable[..., None], getattr(library, "laplacian"))  # noqa: B009


@dataclass(frozen=True)
class MetalLaplacianKernel(LaplacianKernel):
    """
    The stiffness matrix in one Metal kernel, on Apple GPUs.

    Each GPU thread sums the 5^3 neighbors of one unknown node with the separable
    weights in registers; it reproduces :class:`TensorLaplacianKernel` up to
    floating-point rounding, several times faster.
    """

    @override
    def apply(self, level: BrickLevel, halo: torch.Tensor) -> torch.Tensor:
        """
        Return the stiffness matrix times the coefficients at the unknown nodes.

        See :meth:`LaplacianKernel.apply`.

        Raises
        ------
        ValueError
            If the coefficients are not 32-bit floats on an MPS device, or the halos
            hold 2^32 values or more.
        """
        if halo.device.type != "mps" or halo.dtype != torch.float32:
            raise ValueError(
                "Invalid coefficients: the Metal kernel takes 32-bit floats on MPS."
            )
        if halo.numel() >= 2**32:
            raise ValueError(
                "Invalid size: the Metal kernel takes fewer than 2^32 halo values."
            )
        result = torch.empty(
            level.unknown_count, dtype=torch.float32, device=halo.device
        )
        if level.unknown_count == 0:
            return result
        _kernel()(
            halo.contiguous(),
            level.unknown_halo_index.to(torch.int32),
            level.unknown_mass.contiguous(),
            level.unknown_stiffness.contiguous(),
            result,
            level.unknown_count,
            threads=level.unknown_count,
        )
        return result
