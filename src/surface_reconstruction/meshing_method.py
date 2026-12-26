from __future__ import annotations

from enum import Enum

from .surface_mesher import SurfaceMesher
from .surface_meshers import GraphCutMesher, PoissonMesher


class MeshingMethod(Enum):
    """
    Method that meshes the surface of samples.

    Attributes
    ----------
    SCREENED_POISSON : MeshingMethod
        Iso-surface of the screened Poisson indicator function, from oriented
        samples: smooth, closed, and robust to noise and gaps.
    DELAUNAY_GRAPH_CUT : MeshingMethod
        Delaunay facets that a minimum cut of visibility selects, from samples with
        their cameras: keeps sharp detail and thin structures, open where unseen.
    """

    SCREENED_POISSON = "screened_poisson"
    DELAUNAY_GRAPH_CUT = "delaunay_graph_cut"

    def build(self) -> SurfaceMesher:
        """
        Return the method with its default settings.

        Construct :class:`PoissonMesher` or :class:`GraphCutMesher` directly to
        tune it.

        Returns
        -------
        SurfaceMesher
            The mesher.
        """
        match self:
            case MeshingMethod.SCREENED_POISSON:
                return PoissonMesher()
            case MeshingMethod.DELAUNAY_GRAPH_CUT:
                return GraphCutMesher()
