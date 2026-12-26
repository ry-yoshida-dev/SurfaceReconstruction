from __future__ import annotations

from enum import StrEnum

import torch


class Device(StrEnum):
    """
    Compute device of the reconstruction.

    Attributes
    ----------
    AUTO : str
        Best available device: CUDA, then Apple Silicon (MPS), then CPU.
    CPU : str
        CPU, with PyTorch's own threads.
    CUDA : str
        Current CUDA GPU.
    MPS : str
        Apple Silicon GPU through Metal Performance Shaders.
    """

    AUTO = "auto"
    CPU = "cpu"
    CUDA = "cuda"
    MPS = "mps"

    def resolve(self) -> torch.device:
        """
        Return the PyTorch device.

        Raises
        ------
        RuntimeError
            If CUDA or MPS was requested but is not available.
        """
        match self:
            case Device.AUTO:
                if torch.cuda.is_available():
                    return torch.device(Device.CUDA)
                if torch.backends.mps.is_available():
                    return torch.device(Device.MPS)
                return torch.device(Device.CPU)
            case Device.CPU:
                return torch.device(Device.CPU)
            case Device.CUDA:
                if not torch.cuda.is_available():
                    raise RuntimeError("CUDA was requested but is not available.")
                return torch.device(Device.CUDA)
            case Device.MPS:
                if not torch.backends.mps.is_available():
                    raise RuntimeError("MPS was requested but is not available.")
                return torch.device(Device.MPS)
