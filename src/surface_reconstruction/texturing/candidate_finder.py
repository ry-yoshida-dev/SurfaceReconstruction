from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import torch
from array_type import BoolArray, Float64Array, Int64Array
from camera_parameter import CameraModel
from rotation import SingleRotation

from ..mesh.triangle_mesh import TriangleMesh
from .data_term import DataTerm
from .gradient_operator import GradientOperator
from .mesh_rasterizer import MeshRasterizer
from .texture_view import TextureView
from .view_candidates import ViewCandidates
from .view_raster import ViewRaster


@dataclass(frozen=True)
class CandidateFinder:
    """
    The views that see each face whole, scored by a data term.

    A view is a candidate for a face when the face turns toward it, its corners
    project inside the image away from the border, and nothing hides it: at every
    pixel center it covers, and at its corners and centroid, it lies no farther
    than the depth that the view's z-buffer holds there, within a relative
    tolerance. Nor is a view one for a face that wraps around its panorama. A face seen only in part would copy the occluder into its texture,
    so partial views are not candidates. Views that see a face at a grazing angle
    stretch its texture and mix in what lies beyond its silhouette, so they remain
    candidates only for faces that no view sees more frontally.

    Parameters
    ----------
    data_term : DataTerm, default DataTerm.GRADIENT_MAGNITUDE
        Score of a candidate.
    min_cosine : float, default 0.0
        Cosine between the face normal and the direction to the camera above which
        the face turns toward it.
    preferred_cosine : float, default 0.2
        Cosine below which a view is a candidate only if no view of the face
        reaches it; at most the minimum cosine disables the preference.
    depth_tolerance : float, default 0.01
        Distance beyond the z-buffer, relative to it, that still counts as seen.
    border : int, default 2
        Pixels along the image border where corners may not project.
    gradient_operator : GradientOperator, default GradientOperator.SOBEL
        Kernel of the image gradient of the gradient magnitude data term.
    luminance_weights : tuple[float, float, float], default (0.299, 0.587, 0.114)
        RGB weights of the luminance whose gradient is taken (Rec. 601 luma).
    rasterizer : MeshRasterizer, default MeshRasterizer()
        Z-buffer rendering of the mesh.

    Raises
    ------
    ValueError
        If a value is out of range.
    """

    data_term: DataTerm = DataTerm.GRADIENT_MAGNITUDE
    min_cosine: float = 0.0
    preferred_cosine: float = 0.2
    depth_tolerance: float = 0.01
    border: int = 2
    gradient_operator: GradientOperator = GradientOperator.SOBEL
    luminance_weights: tuple[float, float, float] = (0.299, 0.587, 0.114)
    rasterizer: MeshRasterizer = field(default_factory=MeshRasterizer)

    def __post_init__(self) -> None:
        """Validate the settings."""
        if not -1.0 <= self.min_cosine < 1.0:
            raise ValueError("Invalid minimum cosine: it must be in [-1, 1).")
        if not -1.0 <= self.preferred_cosine <= 1.0:
            raise ValueError("Invalid preferred cosine: it must be in [-1, 1].")
        if not self.depth_tolerance >= 0.0:
            raise ValueError("Invalid depth tolerance: it must be nonnegative.")
        if self.border < 0:
            raise ValueError("Invalid border: it must be nonnegative.")
        if any(weight < 0.0 for weight in self.luminance_weights) or not (
            sum(self.luminance_weights) > 0.0
        ):
            raise ValueError("Invalid luminance weights: nonnegative, not all zero.")

    def find[M: CameraModel, S: SingleRotation](
        self, mesh: TriangleMesh, views: Sequence[TextureView[M, S]]
    ) -> ViewCandidates:
        """
        Return the candidate views of every face.

        Parameters
        ----------
        mesh : TriangleMesh
            Mesh to texture.
        views : Sequence[TextureView]
            Views of the mesh.

        Returns
        -------
        ViewCandidates
            The candidate views of every face.
        """
        found_faces: list[Int64Array] = []
        found_views: list[Int64Array] = []
        found_scores: list[Float64Array] = []
        found_cosines: list[Float64Array] = []
        for index, view in enumerate(views):
            raster = self.rasterizer.rasterize(view, mesh.vertices, mesh.faces)
            faces, scores, cosines = self.view_candidates(mesh, view, raster)
            found_faces.append(faces)
            found_views.append(np.full(len(faces), index, dtype=np.int64))
            found_scores.append(scores)
            found_cosines.append(cosines)
        empty = np.zeros(0, dtype=np.int64)
        no_values = np.zeros(0, dtype=np.float64)
        faces = np.concatenate([empty, *found_faces])
        cosines = np.concatenate([no_values, *found_cosines])
        best = np.full(mesh.face_count, -np.inf)
        np.maximum.at(best, faces, cosines)
        is_kept = np.logical_or(
            cosines >= self.preferred_cosine, best[faces] < self.preferred_cosine
        )
        return ViewCandidates.from_faces(
            faces[is_kept],
            np.concatenate([empty, *found_views])[is_kept],
            np.concatenate([no_values, *found_scores])[is_kept],
            mesh.face_count,
            len(views),
        )

    def view_candidates[M: CameraModel, S: SingleRotation](
        self, mesh: TriangleMesh, view: TextureView[M, S], raster: ViewRaster
    ) -> tuple[Int64Array, Float64Array, Float64Array]:
        """
        Return the faces that one view sees whole, with their scores and cosines.

        Parameters
        ----------
        mesh : TriangleMesh
            Mesh to texture.
        view : TextureView
            The view.
        raster : ViewRaster
            The mesh rendered in the view.

        Returns
        -------
        tuple[Int64Array, Float64Array, Float64Array]
            Faces, (K,), increasing, their scores, (K,), and the cosines between
            their normals and the directions to the camera, (K,).
        """
        vertices, faces = mesh.vertices, mesh.faces
        center = view.camera_center
        centroids = mesh.face_centroids
        toward = center - centroids
        distances = np.sqrt(np.sum(toward**2, axis=1))
        cosines = np.divide(
            np.sum(mesh.face_normals * toward, axis=1),
            distances,
            out=np.full(len(faces), -np.inf),
            where=distances > 0.0,
        )
        pixels, is_projected = view.to_corner_pixels(vertices)
        centroid_pixels, is_centroid_projected = view.to_corner_pixels(centroids)
        occlusion = np.asarray(raster.occlusion.cpu().numpy(), dtype=np.float64)
        is_open = np.logical_and(
            np.logical_and(
                cosines > self.min_cosine, occlusion <= 1.0 + self.depth_tolerance
            ),
            ~view.is_wrapped(vertices, faces, pixels),
        )
        opened = np.flatnonzero(is_open)
        points = np.concatenate(
            [pixels[faces[opened]], centroid_pixels[opened, None, :]], axis=1
        )
        is_valid = np.concatenate(
            [is_projected[faces[opened]], is_centroid_projected[opened, None]], axis=1
        )
        positions = np.concatenate(
            [vertices[faces[opened]], centroids[opened, None, :]], axis=1
        )
        is_seen = self._is_seen(
            view, raster, opened, faces, positions, points, is_valid
        )
        is_candidate = np.zeros(len(faces), dtype=np.bool_)
        is_candidate[opened] = is_seen
        candidates = np.flatnonzero(is_candidate)
        corners = pixels[faces[candidates]]
        to_b = corners[:, 1] - corners[:, 0]
        to_c = corners[:, 2] - corners[:, 0]
        areas = 0.5 * np.abs(to_b[:, 0] * to_c[:, 1] - to_b[:, 1] * to_c[:, 0])
        match self.data_term:
            case DataTerm.PROJECTED_AREA:
                scores = areas
            case DataTerm.GRADIENT_MAGNITUDE:
                scores = self._gradient_integrals(
                    view, raster, candidates, centroid_pixels[candidates], areas
                )
        return candidates, np.asarray(scores, dtype=np.float64), cosines[candidates]

    def _is_seen[M: CameraModel, S: SingleRotation](
        self,
        view: TextureView[M, S],
        raster: ViewRaster,
        faces: Int64Array,
        mesh_faces: Int64Array,
        positions: Float64Array,
        points: Float64Array,
        is_projected: BoolArray,
    ) -> BoolArray:
        """
        Return whether the corners and centroid of faces are not hidden.

        Each point must project inside the image, its corners away from the border,
        and either lie no farther than the depth at its pixel, within the relative
        tolerance, or fall on a pixel that shows the face itself or a face sharing a
        corner with it. The second rule keeps faces seen at grazing angles, whose
        depth changes fast between a point and its pixel center.

        Parameters
        ----------
        faces : Int64Array
            The faces, (K,).
        mesh_faces : Int64Array
            Vertex indices of every face of the mesh, (F, 3).
        positions : Float64Array
            Corners and centroid of every face, (K, 4, 3).
        points : Float64Array
            Corner pixels of the corners and the centroid of every face, (K, 4, 2).
        is_projected : BoolArray
            Whether each point projects validly, (K, 4).
        """
        margins = np.array([self.border] * 3 + [0], dtype=np.float64)
        x = np.floor(points[:, :, 0])
        y = np.floor(points[:, :, 1])
        is_inside = np.logical_and(
            np.logical_and(is_projected, np.logical_and(x >= margins, y >= margins)),
            np.logical_and(x < view.width - margins, y < view.height - margins),
        )
        index = np.asarray(
            np.where(is_inside, y * view.width + x, 0.0), dtype=np.int64
        ).reshape(-1)
        pixel_index = torch.as_tensor(index, device=raster.depth.device)
        depths = np.asarray(
            raster.depth.reshape(-1)[pixel_index].cpu().numpy(), dtype=np.float64
        ).reshape(-1, 4)
        shown = np.asarray(
            raster.face_index.reshape(-1)[pixel_index].cpu().numpy(), dtype=np.int64
        ).reshape(-1, 4)
        distances = np.sqrt(np.sum((positions - view.camera_center) ** 2, axis=2))
        is_near = np.less_equal(distances, depths * (1.0 + self.depth_tolerance))
        shown_corners = mesh_faces[np.maximum(shown, 0)]
        is_adjacent = np.logical_and(
            shown >= 0,
            np.any(
                np.equal(
                    shown_corners[:, :, :, None], mesh_faces[faces][:, None, None, :]
                ),
                axis=(2, 3),
            ),
        )
        is_point_seen = np.logical_and(is_inside, np.logical_or(is_near, is_adjacent))
        return np.all(is_point_seen, axis=1)

    def _gradient_integrals[M: CameraModel, S: SingleRotation](
        self,
        view: TextureView[M, S],
        raster: ViewRaster,
        candidates: Int64Array,
        centroid_pixels: Float64Array,
        areas: Float64Array,
    ) -> Float64Array:
        """Sum the gradient magnitude over the pixels of each face, or estimate it."""
        device = raster.depth.device
        image = np.asarray(view.image)
        scale = 1.0 / 255.0 if image.dtype == np.uint8 else 1.0
        # The raw image goes to the device, a quarter of the floats for 8 bits; it
        # is copied, since the view's image is read-only. MPS takes no 64-bit floats.
        raw = image if image.dtype == np.uint8 else image.astype(np.float32)
        values = torch.tensor(raw, device=device).to(torch.float32) * scale
        if values.ndim == 3:
            weights = torch.tensor(self.luminance_weights, device=device)
            values = values @ (weights / torch.sum(weights))
        padded = torch.nn.functional.pad(
            values[None, None], (1, 1, 1, 1), mode="replicate"
        )
        kernel = torch.as_tensor(
            self.gradient_operator.kernel(), dtype=torch.float32, device=device
        )
        kernels = torch.stack([kernel, kernel.T])[:, None]
        gradients = torch.nn.functional.conv2d(padded, kernels)[0]
        magnitude = torch.sqrt(torch.sum(gradients**2, dim=0)).reshape(-1)
        owners = raster.face_index.reshape(-1)
        is_owned = owners >= 0
        face_count = int(np.max(candidates, initial=-1)) + 1
        integrals = torch.zeros(face_count, dtype=torch.float32, device=device)
        counts = torch.zeros(face_count, dtype=torch.float32, device=device)
        kept = torch.nonzero(is_owned & (owners < face_count)).reshape(-1)
        _ = integrals.index_add_(0, owners[kept], magnitude[kept])
        _ = counts.index_add_(0, owners[kept], torch.ones_like(magnitude[kept]))
        index = torch.as_tensor(candidates, device=device)
        sums = integrals[index].cpu().to(torch.float64).numpy()
        owned = counts[index].cpu().to(torch.float64).numpy()
        # Faces smaller than a pixel own none: their area times the local gradient.
        x = np.clip(np.floor(centroid_pixels[:, 0]), 0, view.width - 1)
        y = np.clip(np.floor(centroid_pixels[:, 1]), 0, view.height - 1)
        at_centroid = (
            magnitude[
                torch.as_tensor((y * view.width + x).astype(np.int64), device=device)
            ]
            .cpu()
            .to(torch.float64)
            .numpy()
        )
        return np.where(owned > 0.0, sums, areas * at_centroid)
