from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import Float32Array, Int64Array
from camera_parameter import CameraModel
from rotation import SingleRotation

from ...mesh.triangle_mesh import TriangleMesh
from ..color_adjuster import ColorAdjuster
from ..texture_view import TextureView


@dataclass(frozen=True)
class IdentityColorAdjuster(ColorAdjuster):
    """Keep the colors of the views as they are."""

    @override
    def adjust[M: CameraModel, S: SingleRotation](
        self, mesh: TriangleMesh, views: Sequence[TextureView[M, S]], labels: Int64Array
    ) -> Float32Array:
        """
        Return zero offsets.

        See :meth:`ColorAdjuster.adjust`.
        """
        return np.zeros((mesh.face_count, 3, 3), dtype=np.float32)
