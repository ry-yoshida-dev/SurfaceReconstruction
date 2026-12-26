from __future__ import annotations

from enum import Enum

import torch


class KernelBackend(Enum):
    """
    Implementation of the heavy kernels.

    The kernels are the stiffness matrix of the Poisson solver and the ray walks of
    graph-cut meshing. Both compute the same results, up to floating-point rounding.

    Attributes
    ----------
    AUTO : KernelBackend
        Metal kernels for 32-bit floats on an MPS device, tensor operations
        elsewhere. The default.
    TENSOR : KernelBackend
        Tensor operations, on any device.
    METAL : KernelBackend
        Metal kernels, for 32-bit floats on MPS devices only.
    """

    AUTO = "auto"
    TENSOR = "tensor"
    METAL = "metal"

    def resolve(self, device: torch.device, dtype: torch.dtype) -> KernelBackend:
        """
        Return the concrete backend for a device and floating type.

        Parameters
        ----------
        device : torch.device
            Compute device.
        dtype : torch.dtype
            Floating type of the tensors.

        Returns
        -------
        KernelBackend
            ``TENSOR`` or ``METAL``.

        Raises
        ------
        ValueError
            If ``METAL`` is asked for with another device or type.
        """
        is_metal_capable = device.type == "mps" and dtype == torch.float32
        match self:
            case KernelBackend.AUTO:
                return KernelBackend.METAL if is_metal_capable else KernelBackend.TENSOR
            case KernelBackend.TENSOR:
                return KernelBackend.TENSOR
            case KernelBackend.METAL:
                if not is_metal_capable:
                    raise ValueError(
                        "Invalid kernel backend: METAL takes 32-bit floats on MPS."
                    )
                return KernelBackend.METAL
