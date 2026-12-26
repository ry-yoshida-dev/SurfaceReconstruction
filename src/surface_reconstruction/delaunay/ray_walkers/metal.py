from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from importlib import resources
from typing import cast, override

import torch

from ..ray_walker import RayWalker
from ..visibility_capacities import VisibilityCapacities
from ..walk_geometry import WalkGeometry


@cache
def _library() -> object:
    # Compiled once per process, on first use.
    source = resources.files(__package__).joinpath("ray_walk.metal").read_text()
    return cast(object, torch.mps.compile_shader(source))


def _kernel(name: str) -> Callable[..., None]:
    """Return a kernel of the compiled library."""
    return cast(Callable[..., None], getattr(_library(), name))


@dataclass(frozen=True)
class MetalRayWalker(RayWalker):
    """
    Ray walks in Metal kernels, on Apple GPUs.

    Each GPU thread walks one segment to its end, adding to the capacities with
    atomic additions, many times faster than :class:`TensorRayWalker`. Its
    arithmetic follows the tensor walker's operation by operation, without fast
    math or fused operations, so the two walk the same cells; capacities agree up
    to the order of the floating-point additions, which also varies between runs.

    Parameters
    ----------
    max_steps : int, default 100_000
        Most facets that one segment may cross; a segment that has not ended by
        then leaves no evidence of where it ends.
    """

    max_steps: int = 100_000

    def _check(self, geometry: WalkGeometry, starts: torch.Tensor) -> None:
        """Raise if the tensors are not 32-bit floats on MPS or too many."""
        if (
            geometry.planes.device.type != "mps"
            or geometry.planes.dtype != torch.float32
        ):
            raise ValueError(
                "Invalid geometry: the Metal kernels take 32-bit floats on MPS."
            )
        if (
            geometry.tetrahedron_count * 16 >= 2**31
            or len(geometry.points) * 3 >= 2**31
            or len(starts) >= 2**31
        ):
            raise ValueError("Invalid size: the Metal kernels take 32-bit indices.")

    def _geometry(self, geometry: WalkGeometry) -> tuple[torch.Tensor, ...]:
        """Return the geometry buffers of the kernels."""
        return (
            geometry.points.contiguous(),
            geometry.tetrahedra.to(torch.int32),
            geometry.planes.contiguous(),
            geometry.neighbors.to(torch.int32),
            geometry.mirrors.to(torch.int32),
        )

    @override
    def free_space(
        self,
        geometry: WalkGeometry,
        vertices: torch.Tensor,
        starts: torch.Tensor,
        directions: torch.Tensor,
        weights: torch.Tensor,
        sigmas: torch.Tensor,
    ) -> VisibilityCapacities:
        """
        Accumulate the free-space evidence of lines of sight.

        See :meth:`RayWalker.free_space`.

        Raises
        ------
        ValueError
            If the tensors are not 32-bit floats on an MPS device or exceed 32-bit
            indices.
        """
        self._check(geometry, starts)
        count = geometry.tetrahedron_count
        device = geometry.planes.device
        incoming = torch.zeros(count * 4, dtype=torch.float32, device=device)
        cameras = torch.zeros(count, dtype=torch.float32, device=device)
        beyond = torch.zeros(count * 4, dtype=torch.float32, device=device)
        if len(starts) > 0:
            _kernel("free_space")(
                *self._geometry(geometry),
                vertices.to(torch.int32),
                starts.to(torch.int32),
                directions.to(torch.float32).contiguous(),
                weights.to(torch.float32).contiguous(),
                sigmas.to(torch.float32).contiguous(),
                incoming,
                cameras,
                beyond,
                len(starts),
                self.max_steps,
                threads=len(starts),
            )
        return VisibilityCapacities(
            incoming=incoming.view(count, 4),
            cameras=cameras,
            beyond_hull=beyond.view(count, 4),
        )

    @override
    def end_cells(
        self,
        geometry: WalkGeometry,
        vertices: torch.Tensor,
        starts: torch.Tensor,
        directions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Return the cell in which each segment ends.

        See :meth:`RayWalker.end_cells`.

        Raises
        ------
        ValueError
            If the tensors are not 32-bit floats on an MPS device or exceed 32-bit
            indices.
        """
        self._check(geometry, starts)
        device = geometry.planes.device
        last = torch.zeros(len(starts), dtype=torch.int32, device=device)
        exits = torch.zeros(len(starts), dtype=torch.int32, device=device)
        if len(starts) > 0:
            _kernel("end_cells")(
                *self._geometry(geometry),
                vertices.to(torch.int32),
                starts.to(torch.int32),
                directions.to(torch.float32).contiguous(),
                last,
                exits,
                len(starts),
                self.max_steps,
                threads=len(starts),
            )
        return last.to(torch.int64), exits.to(torch.int64)
