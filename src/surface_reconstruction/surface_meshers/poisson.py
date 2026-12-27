from __future__ import annotations

from dataclasses import dataclass, field
from typing import override

from ..cleaning.sample_distance_trimmer import SampleDistanceTrimmer
from ..color_transferrer import ColorTransferrer
from ..mesh.triangle_mesh import TriangleMesh
from ..oriented_points import OrientedPoints
from ..poisson.screened_poisson import ScreenedPoisson
from ..poisson.surface_extractor import SurfaceExtractor
from ..surface_mesher import SurfaceMesher


@dataclass(frozen=True)
class PoissonMesher(SurfaceMesher):
    """
    Iso-surface of the screened Poisson indicator function of the samples.

    Needs normals, not visibility. The surface is closed: optionally, the faces far
    from every sample, which close it over regions without data, are trimmed.

    Parameters
    ----------
    reconstruction : ScreenedPoisson, default ScreenedPoisson()
        Indicator function of the samples.
    extractor : SurfaceExtractor, default SurfaceExtractor()
        Iso-surface of the function.
    trimmer : SampleDistanceTrimmer or None, default None
        Removes the faces far from the samples; None keeps the closed surface.
    color_transferrer : ColorTransferrer, default ColorTransferrer()
        Vertex colors from colored samples.
    """

    reconstruction: ScreenedPoisson = field(default_factory=ScreenedPoisson)
    extractor: SurfaceExtractor = field(default_factory=SurfaceExtractor)
    trimmer: SampleDistanceTrimmer | None = None
    color_transferrer: ColorTransferrer = field(default_factory=ColorTransferrer)

    @override
    def mesh(self, samples: OrientedPoints) -> TriangleMesh:
        """
        Mesh the surface of samples.

        See :meth:`SurfaceMesher.mesh`.
        """
        mesh = self.extractor.extract(self.reconstruction.reconstruct(samples))
        if self.trimmer is not None:
            mesh = self.trimmer.trim(mesh, samples.points)
        if samples.colors is None:
            return mesh
        return self.color_transferrer.transfer(mesh, samples.points, samples.colors)
