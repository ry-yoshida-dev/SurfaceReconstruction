from __future__ import annotations

from dataclasses import dataclass

from graph_analysis.algorithms import MaximumFlowMethod

from ..device import Device
from ..kernel_backend import KernelBackend
from ..precision import Precision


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
    jitter : float, default 1e-5
        Largest displacement of the points, relative to the size of the scene, for
        the tetrahedralization and the walks, deterministic per point order; it
        puts cospherical points, as on grids, in general position, without flat
        tetrahedra. The mesh keeps the exact positions.
    neighbor_count : int, default 8
        Neighbor k whose distance measures a point's spacing.
    maximum_flow_method : MaximumFlowMethod, default MaximumFlowMethod.DINIC
        Maximum flow algorithm of the minimum cut.
    device : Device, default Device.AUTO
        Device of the ray walks.
    precision : Precision, default Precision.SINGLE
        Floating-point precision of the ray walks; the walks run in the unit cube
        around the samples, so single precision resolves about a ten-millionth of
        the scene.
    kernel_backend : KernelBackend, default KernelBackend.AUTO
        Implementation of the ray walks.
    is_split_at_pinches : bool, default True
        Whether to cut the surface apart where it touches itself in an edge or a
        vertex, by repeating the points there for each sheet, so that the mesh is a
        manifold; False shares them, and leaves edges with four faces or more. The
        surface covers the same positions either way.

    Raises
    ------
    ValueError
        If a value is out of range.
    """

    sigma_factor: float = 0.5
    behind_factor: float = 0.05
    quality_weight: float = 1.0
    hull_smoothness: float = 1.0
    jitter: float = 1e-5
    neighbor_count: int = 8
    maximum_flow_method: MaximumFlowMethod = MaximumFlowMethod.DINIC
    device: Device = Device.AUTO
    precision: Precision = Precision.SINGLE
    kernel_backend: KernelBackend = KernelBackend.AUTO
    is_split_at_pinches: bool = True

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
        if not 0.0 <= self.jitter < 1e-2:
            raise ValueError("Invalid jitter: it must be in [0, 0.01).")
        if self.neighbor_count < 1:
            raise ValueError("Invalid neighbor count: at least one.")
