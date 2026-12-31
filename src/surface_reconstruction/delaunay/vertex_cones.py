from __future__ import annotations

from dataclasses import dataclass

import torch

from .tetrahedralization import Tetrahedralization
from .walk_geometry import WalkGeometry

_CHUNK = 2**16


@dataclass(frozen=True, eq=False)
class VertexCones:
    """
    Tetrahedra around every vertex, to find the one a direction leaves the vertex into.

    A direction from a vertex enters the tetrahedron whose three facets through the
    vertex it points inside of. Of the tetrahedra around the vertex, the one that it
    points most inside of is taken, which is robust to rounding when the direction
    runs along a facet.

    Parameters
    ----------
    geometry : WalkGeometry
        Tensors of the tetrahedralization.
    offsets : torch.Tensor
        Start of each vertex's tetrahedra, int64 (N + 1,).
    tetrahedra : torch.Tensor
        Tetrahedron of every incidence, int64 (4T,).
    corners : torch.Tensor
        Corner of the vertex in the tetrahedron of every incidence, int64 (4T,).
    """

    geometry: WalkGeometry
    offsets: torch.Tensor
    tetrahedra: torch.Tensor
    corners: torch.Tensor

    @classmethod
    def from_tetrahedralization(
        cls, tetrahedralization: Tetrahedralization, geometry: WalkGeometry
    ) -> VertexCones:
        """
        Gather the tetrahedra around every vertex.

        Parameters
        ----------
        tetrahedralization : Tetrahedralization
            Tetrahedralization of the vertices.
        geometry : WalkGeometry
            Its tensors on the compute device.

        Returns
        -------
        VertexCones
            The incidences.
        """
        offsets, tetrahedra, corners = tetrahedralization.vertex_tetrahedra
        device = geometry.planes.device
        return cls(
            geometry=geometry,
            offsets=torch.tensor(offsets, device=device),
            tetrahedra=torch.tensor(tetrahedra, device=device),
            corners=torch.tensor(corners, device=device),
        )

    def locate(self, vertices: torch.Tensor, directions: torch.Tensor) -> torch.Tensor:
        """
        Return the tetrahedron that each direction leaves its vertex into.

        Parameters
        ----------
        vertices : torch.Tensor
            Vertex of each query, int64 (R,), each a corner of some tetrahedron.
        directions : torch.Tensor
            Direction of each query, (R, 3).

        Returns
        -------
        torch.Tensor
            Tetrahedra, int64 (R,).
        """
        located: list[torch.Tensor] = []
        for start in range(0, len(vertices), _CHUNK):
            vertex = vertices[start : start + _CHUNK]
            direction = directions[start : start + _CHUNK]
            first = self.offsets[vertex]
            counts = self.offsets[vertex + 1] - first
            query = torch.repeat_interleave(
                torch.arange(len(vertex), device=vertex.device), counts
            )
            within = (
                torch.arange(len(query), device=vertex.device)
                - (torch.cumsum(counts, dim=0) - counts)[query]
            )
            incidence = first[query] + within
            tetrahedra = self.tetrahedra[incidence]
            normals = self.geometry.planes[tetrahedra, :, :3]
            inward = -torch.sum(normals * direction[query][:, None, :], dim=2)
            # The facet opposite the vertex does not pass through it.
            is_opposite = torch.eq(
                torch.arange(4, device=vertex.device)[None, :],
                self.corners[incidence][:, None],
            )
            scores = torch.min(
                torch.where(is_opposite, torch.inf, inward), dim=1
            ).values
            best = torch.full(
                (len(vertex),), -torch.inf, dtype=scores.dtype, device=vertex.device
            ).scatter_reduce(0, query, scores, reduce="amax")
            # Of tetrahedra that tie, the first.
            candidates = torch.where(
                torch.eq(scores, best[query]),
                tetrahedra,
                self.geometry.tetrahedron_count,
            )
            chosen = torch.full(
                (len(vertex),),
                self.geometry.tetrahedron_count,
                dtype=torch.int64,
                device=vertex.device,
            ).scatter_reduce(0, query, candidates, reduce="amin")
            located.append(chosen)
        if not located:
            return torch.zeros(0, dtype=torch.int64, device=vertices.device)
        return torch.cat(located)
