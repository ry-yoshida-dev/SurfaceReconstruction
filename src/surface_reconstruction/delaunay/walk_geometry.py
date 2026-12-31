from __future__ import annotations

from dataclasses import dataclass

import torch

from .tetrahedralization import Tetrahedralization


@dataclass(frozen=True, eq=False)
class WalkGeometry:
    """
    Tetrahedralization tensors that ray walks read, on the compute device.

    Parameters
    ----------
    points : torch.Tensor
        Vertex positions, (N, 3).
    tetrahedra : torch.Tensor
        Corners of every tetrahedron, int64 (T, 4).
    planes : torch.Tensor
        Outward unit normal and offset of every facet, (T, 4, 4).
    neighbors : torch.Tensor
        Tetrahedron across every facet, int64 (T, 4), or -1.
    mirrors : torch.Tensor
        Index of every facet in the neighbor across it, int64 (T, 4), or -1.
    """

    points: torch.Tensor
    tetrahedra: torch.Tensor
    planes: torch.Tensor
    neighbors: torch.Tensor
    mirrors: torch.Tensor

    @classmethod
    def from_tetrahedralization(
        cls,
        tetrahedralization: Tetrahedralization,
        device: torch.device,
        dtype: torch.dtype,
    ) -> WalkGeometry:
        """
        Copy the tensors of a tetrahedralization to a device.

        Parameters
        ----------
        tetrahedralization : Tetrahedralization
            Tetrahedralization to walk.
        device : torch.device
            Compute device.
        dtype : torch.dtype
            Floating type of the points and planes.

        Returns
        -------
        WalkGeometry
            The tensors.
        """
        return cls(
            points=torch.tensor(tetrahedralization.points, dtype=dtype, device=device),
            tetrahedra=torch.tensor(tetrahedralization.tetrahedra, device=device),
            planes=torch.tensor(
                tetrahedralization.facet_planes, dtype=dtype, device=device
            ),
            neighbors=torch.tensor(tetrahedralization.neighbors, device=device),
            mirrors=torch.tensor(tetrahedralization.mirrors, device=device),
        )

    @property
    def tetrahedron_count(self) -> int:
        """Return the number of tetrahedra T."""
        return len(self.neighbors)
