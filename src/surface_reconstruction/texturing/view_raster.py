from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True, eq=False)
class ViewRaster:
    """
    The nearest face at every pixel of one view, and how much of each is hidden.

    Parameters
    ----------
    face_index : torch.Tensor
        Face seen at every pixel, or -1 where none is, int64 (H, W).
    depth : torch.Tensor
        Distance from the camera center to the surface seen at every pixel, inf
        where none is, float32 (H, W).
    occlusion : torch.Tensor
        Largest ratio, over the pixel centers that each face covers, of its depth to
        the nearest depth there, float32 (F,): one where the face is in front
        everywhere, above where something hides part of it, and zero for faces that
        cover no pixel center.
    """

    face_index: torch.Tensor
    depth: torch.Tensor
    occlusion: torch.Tensor

    @property
    def height(self) -> int:
        """Return the image height H."""
        return int(self.face_index.shape[0])

    @property
    def width(self) -> int:
        """Return the image width W."""
        return int(self.face_index.shape[1])
