from __future__ import annotations

from enum import StrEnum

import torch


class Precision(StrEnum):
    """
    Floating-point precision of the tensors.

    Attributes
    ----------
    SINGLE : str
        32-bit floats: the precision of GPUs, and the only one of Apple Silicon.
    DOUBLE : str
        64-bit floats, for the CPU and CUDA.
    """

    SINGLE = "single"
    DOUBLE = "double"

    def on(self, device: torch.device) -> torch.dtype:
        """
        Return the PyTorch floating type, checked against a device.

        Parameters
        ----------
        device : torch.device
            Device of the tensors.

        Returns
        -------
        torch.dtype
            The floating type.

        Raises
        ------
        ValueError
            If double precision is asked for on an MPS device, which lacks it.
        """
        if self is Precision.DOUBLE and device.type == "mps":
            raise ValueError("Invalid precision: MPS devices have no 64-bit floats.")
        return self.dtype

    @property
    def dtype(self) -> torch.dtype:
        """Return the PyTorch floating type."""
        match self:
            case Precision.SINGLE:
                return torch.float32
            case Precision.DOUBLE:
                return torch.float64
