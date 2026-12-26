from __future__ import annotations

from enum import Enum

import torch

from .laplacian_kernel import LaplacianKernel
from .laplacian_kernels import MetalLaplacianKernel, TensorLaplacianKernel


class KernelBackend(Enum):
    """
    Which implementation applies the stiffness matrix in the solver.

    Both compute the same products, up to floating-point rounding.

    Attributes
    ----------
    AUTO : KernelBackend
        The Metal kernel for 32-bit floats on an MPS device, tensor operations
        elsewhere. The default.
    TENSOR : KernelBackend
        Tensor operations, on any device.
    METAL : KernelBackend
        One Metal kernel, for 32-bit floats on MPS devices only.
    """

    AUTO = "auto"
    TENSOR = "tensor"
    METAL = "metal"

    def build(self, device: torch.device, dtype: torch.dtype) -> LaplacianKernel:
        """
        Return the kernel for a device and floating type.

        Parameters
        ----------
        device : torch.device
            Compute device.
        dtype : torch.dtype
            Floating type of the coefficients.

        Returns
        -------
        LaplacianKernel
            The kernel.

        Raises
        ------
        ValueError
            If ``METAL`` is asked for with another device or type.
        """
        is_metal_capable = device.type == "mps" and dtype == torch.float32
        match self:
            case KernelBackend.AUTO:
                backend = (
                    KernelBackend.METAL if is_metal_capable else KernelBackend.TENSOR
                )
                return backend.build(device, dtype)
            case KernelBackend.TENSOR:
                return TensorLaplacianKernel()
            case KernelBackend.METAL:
                if not is_metal_capable:
                    raise ValueError(
                        "Invalid kernel backend: METAL takes 32-bit floats on MPS."
                    )
                return MetalLaplacianKernel()
