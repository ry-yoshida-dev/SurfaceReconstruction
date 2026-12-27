from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from camera_parameter import CameraModel
from rotation import SingleRotation

from ..mesh.triangle_mesh import TriangleMesh
from .candidate_finder import CandidateFinder
from .color_adjuster import ColorAdjuster
from .color_adjusters.global_leveling import GlobalLevelingColorAdjuster
from .texture_atlas_builder import TextureAtlasBuilder
from .texture_view import TextureView
from .textured_mesh import TexturedMesh
from .view_labeler import ViewLabeler
from .view_labelers.alpha_expansion import AlphaExpansionLabeler


@dataclass(frozen=True)
class MeshTexturer:
    """
    Texture mapping of a mesh from calibrated photographs (Waechter et al., 2014).

    Each face finds the views that see it whole and scores them; a labeler picks
    one view per face, trading quality against seams; a color adjuster levels the
    views across the seams; the atlas builder cuts the patches out of the images
    and packs them on texture pages.

    Parameters
    ----------
    candidate_finder : CandidateFinder, default CandidateFinder()
        Visible views of every face and their scores.
    labeler : ViewLabeler, default AlphaExpansionLabeler()
        View of every face; see :class:`ViewSelection` for the methods.
    color_adjuster : ColorAdjuster, default GlobalLevelingColorAdjuster()
        Color offsets across seams; see :class:`ColorAdjustment` for the methods.
    atlas_builder : TextureAtlasBuilder, default TextureAtlasBuilder()
        Layout and baking of the texture pages.
    """

    candidate_finder: CandidateFinder = field(default_factory=CandidateFinder)
    labeler: ViewLabeler = field(default_factory=AlphaExpansionLabeler)
    color_adjuster: ColorAdjuster = field(default_factory=GlobalLevelingColorAdjuster)
    atlas_builder: TextureAtlasBuilder = field(default_factory=TextureAtlasBuilder)

    def texture[M: CameraModel, S: SingleRotation](
        self, mesh: TriangleMesh, views: Sequence[TextureView[M, S]]
    ) -> TexturedMesh:
        """
        Texture a mesh from its views.

        Parameters
        ----------
        mesh : TriangleMesh
            Mesh to texture, in the world frame of the cameras.
        views : Sequence[TextureView]
            Photographs of the mesh with their cameras.

        Returns
        -------
        TexturedMesh
            The mesh with texture coordinates and pages.
        """
        candidates = self.candidate_finder.find(mesh, views)
        labels = self.labeler.label(candidates, mesh.face_adjacency)
        offsets = self.color_adjuster.adjust(mesh, views, labels)
        return self.atlas_builder.build(mesh, views, labels, offsets)
