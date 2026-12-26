from __future__ import annotations

from dataclasses import dataclass

from graph_analysis.algorithms import MaximumFlowMethod

from ..device import Device
from ..kernel_backend import KernelBackend


@dataclass(frozen=True)
class GraphCutParameters:
    """
    Settings of the Delaunay graph-cut reconstruction.

    Parameters
    ----------
    sigma_factor : float, default 0.5
        Distance scale of the visibility term near each point, as a multiple of the
        point's spacing: facets closer to the point than about this cost less to cut.
    behind_factor : float, default 0.05
        Distance behind each point along its lines of sight, as a multiple of its
        spacing, of the cell that they mark as inside; small values take the cell
        directly behind the point, as Labatut et al. do.
    quality_weight : float, default 1.0
        Weight of the surface quality term per facet, relative to the mean weight of
        a line of sight; it favors facets on which the empty spheres of both sides
        are nearly tangent, and so suppresses spikes and slivers.
    hull_smoothness : float, default 1.0
        Cost of separating the infinite cells beyond two convex hull facets that
        share an edge, relative to the mean weight of a line of sight; hull facets
        that no line of sight reaches take the side of their neighbors.
    neighbor_count : int, default 8
        Neighbor k whose distance measures a point's spacing.
    maximum_flow_method : MaximumFlowMethod, default MaximumFlowMethod.DINIC
        Maximum flow algorithm of the minimum cut.
    device : Device, default Device.AUTO
        Device of the ray walks.
    kernel_backend : KernelBackend, default KernelBackend.AUTO
        Implementation of the ray walks.

    Raises
    ------
    ValueError
        If a value is out of range.
    """

    sigma_factor: float = 0.5
    behind_factor: float = 0.05
    quality_weight: float = 1.0
    hull_smoothness: float = 1.0
    neighbor_count: int = 8
    maximum_flow_method: MaximumFlowMethod = MaximumFlowMethod.DINIC
    device: Device = Device.AUTO
    kernel_backend: KernelBackend = KernelBackend.AUTO

    def __post_init__(self) -> None:
        """Validate the settings."""
        if not self.sigma_factor > 0.0:
            raise ValueError("Invalid sigma factor: it must be positive.")
        if not self.behind_factor > 0.0:
            raise ValueError("Invalid behind factor: it must be positive.")
        if not self.quality_weight >= 0.0:
            raise ValueError("Invalid quality weight: it must be nonnegative.")
        if not self.hull_smoothness >= 0.0:
            raise ValueError("Invalid hull smoothness: it must be nonnegative.")
        if self.neighbor_count < 1:
            raise ValueError("Invalid neighbor count: at least one.")
