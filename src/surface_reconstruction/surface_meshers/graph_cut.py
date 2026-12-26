from __future__ import annotations

from dataclasses import dataclass, field
from typing import override

from ..delaunay.delaunay_graph_cut import DelaunayGraphCut
from ..mesh.triangle_mesh import TriangleMesh
from ..oriented_points import OrientedPoints
from ..surface_mesher import SurfaceMesher


@dataclass(frozen=True)
class GraphCutMesher(SurfaceMesher):
    """
    Delaunay facets between the free space and the inside that visibility implies.

    Needs visibility, not normals. The mesh interpolates the samples, keeping their
    colors, and is open where the cameras saw nothing.

    Parameters
    ----------
    reconstruction : DelaunayGraphCut, default DelaunayGraphCut()
        The graph-cut reconstruction.
    """

    reconstruction: DelaunayGraphCut = field(default_factory=DelaunayGraphCut)

    @override
    def mesh(self, samples: OrientedPoints) -> TriangleMesh:
        """
        Mesh the surface of samples.

        See :meth:`SurfaceMesher.mesh`.
        """
        return self.reconstruction.reconstruct(samples)
