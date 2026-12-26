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

    @property
    def dtype(self) -> torch.dtype:
        """Return the PyTorch floating type."""
        match self:
            case Precision.SINGLE:
                return torch.float32
            case Precision.DOUBLE:
                return torch.float64
