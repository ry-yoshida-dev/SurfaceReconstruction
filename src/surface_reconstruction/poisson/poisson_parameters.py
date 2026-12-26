from __future__ import annotations

from dataclasses import dataclass

from ..device import Device
from ..kernel_backend import KernelBackend
from ..precision import Precision


@dataclass(frozen=True)
class PoissonParameters:
    """
    Settings of the screened Poisson reconstruction.

    Parameters
    ----------
    max_depth : int, default 8
        Finest depth of the octree: its cells are 2^-max_depth of the cube.
    full_depth : int, default 5
        Depth down to which the octree covers the whole cube.
    samples_per_node : float, default 1.5
        Weight of samples a cell needs to be refined: each sample sits at the finest
        depth whose cell holds this much weight, so sparse or noisy regions are
        reconstructed coarser and smoother. Larger values suit noisier points.
    screening_weight : float, default 4.0
        Weight of the screening term that pulls the indicator function towards its
        value at the samples; zero solves the plain Poisson equation. At depth d the
        weight is scaled by 2^d, like the Laplacian.
    scale : float, default 1.1
        Ratio of the edge of the reconstruction cube to the longest edge of the
        bounding box of the samples.
    iterations : int, default 32
        Maximum conjugate gradient iterations at each depth.
    tolerance : float, default 1e-4
        Relative residual at which the iterations at a depth stop.
    device : Device, default Device.AUTO
        Device to compute on.
    precision : Precision, default Precision.SINGLE
        Floating-point precision of the tensors.
    kernel_backend : KernelBackend, default KernelBackend.AUTO
        Implementation of the stiffness matrix in the solver.

    Raises
    ------
    ValueError
        If a value is out of range.
    """

    max_depth: int = 8
    full_depth: int = 5
    samples_per_node: float = 1.5
    screening_weight: float = 4.0
    scale: float = 1.1
    iterations: int = 32
    tolerance: float = 1e-4
    device: Device = Device.AUTO
    precision: Precision = Precision.SINGLE
    kernel_backend: KernelBackend = KernelBackend.AUTO

    def __post_init__(self) -> None:
        """Validate the settings."""
        if not 0 <= self.full_depth <= self.max_depth <= 16:
            raise ValueError("Invalid depths: 0 <= full_depth <= max_depth <= 16.")
        if not self.samples_per_node > 0.0:
            raise ValueError("Invalid samples per node: it must be positive.")
        if not self.screening_weight >= 0.0:
            raise ValueError("Invalid screening weight: it must be nonnegative.")
        if not self.scale >= 1.0:
            raise ValueError("Invalid scale: it must be at least one.")
        if self.iterations < 1:
            raise ValueError("Invalid iterations: at least one.")
        if not self.tolerance >= 0.0:
            raise ValueError("Invalid tolerance: it must be nonnegative.")
