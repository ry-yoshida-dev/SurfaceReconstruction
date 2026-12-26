from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from array_type import Float32Array, Int64Array
from camera_parameter import CameraModel
from rotation import SingleRotation

from ..mesh.triangle_mesh import TriangleMesh
from .texture_view import TextureView


class ColorAdjuster(ABC):
    """Color corrections that hide the seams between views."""

    @abstractmethod
    def adjust[M: CameraModel, S: SingleRotation](
        self, mesh: TriangleMesh, views: Sequence[TextureView[M, S]], labels: Int64Array
    ) -> Float32Array:
        """
        Return the color offset of every face corner.

        The texture of a face adds to the colors of its view the offsets of its
        corners, interpolated across the face.

        Parameters
        ----------
        mesh : TriangleMesh
            The mesh.
        views : Sequence[TextureView]
            Views of the mesh.
        labels : Int64Array
            View of every face, (F,), or -1.

        Returns
        -------
        Float32Array
            RGB offsets in [-1, 1] units of the color range, (F, 3, 3); zero for
            unlabeled faces.
        """
