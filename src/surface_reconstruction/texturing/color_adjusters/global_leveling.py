from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import Float32Array, Float64Array, Int64Array
from camera_parameter import CameraModel
from rotation import SingleRotation
from scipy.sparse import coo_array, csr_array, identity
from scipy.sparse.linalg import splu

from ...mesh.triangle_mesh import TriangleMesh
from ..color_adjuster import ColorAdjuster
from ..image_sampler import ImageSampler
from ..texture_view import TextureView


@dataclass(frozen=True)
class GlobalLevelingColorAdjuster(ColorAdjuster):
    """
    Global seam leveling (Lempitsky and Ivanov, 2007; Waechter et al., 2014).

    Every vertex gets one color offset per view among its faces. Along a seam edge
    the colors of the two views, plus their offsets, should agree; along every edge
    inside a view's patch the offsets should vary little. The offsets minimize

        sum over seam edge ends (d + g_a - g_b)^2
        + regularization * sum over the sides of the faces (g_a - g_b)^2
        + damping * sum g^2,

    in which an edge between two faces of a patch counts once for each of them. It is
    a sparse least squares problem whose normal equations are factorized once per
    weighting and solved for the three channels together. Seam terms take the
    Huber loss, minimized by iteratively reweighted least squares, so the few seam
    ends where the views disagree for other reasons than their exposure, such as an
    edge of the texture blurred differently, do not pull the offsets. The color
    difference d of the two views at an end of a seam edge is the mean over samples
    along the edge, weighted toward that end, which is robust where a vertex sits
    on an edge of the texture itself. Differences of exposure and white
    balance between views thus spread smoothly over the patches.

    Parameters
    ----------
    regularization : float, default 1.0
        Weight of the smoothness of the offsets along patch edges.
    damping : float, default 1e-4
        Weight that pulls the offsets toward zero and fixes their common level.
    samples_per_edge : int, default 8
        Color samples along every seam edge.
    huber_threshold : float, default 0.02
        Seam residual, in units of the color range, beyond which the Huber loss
        grows linearly; infinity gives plain least squares.
    max_reweightings : int, default 10
        Most solves with updated Huber weights after the first.
    weight_tolerance : float, default 1e-3
        Reweighting stops once no Huber weight changes by more than this.

    Raises
    ------
    ValueError
        If a weight is not positive.
    """

    regularization: float = 1.0
    damping: float = 1e-4
    samples_per_edge: int = 8
    huber_threshold: float = 0.02
    max_reweightings: int = 10
    weight_tolerance: float = 1e-3

    def __post_init__(self) -> None:
        """Validate the weights."""
        if not self.regularization > 0.0:
            raise ValueError("Invalid regularization: it must be positive.")
        if not self.damping > 0.0:
            raise ValueError("Invalid damping: it must be positive.")
        if self.samples_per_edge < 1:
            raise ValueError("Invalid sample count: at least one per edge.")
        if not self.huber_threshold > 0.0:
            raise ValueError("Invalid Huber threshold: it must be positive.")
        if self.max_reweightings < 0:
            raise ValueError("Invalid reweightings: it must be nonnegative.")
        if not self.weight_tolerance >= 0.0:
            raise ValueError("Invalid weight tolerance: it must be nonnegative.")

    @override
    def adjust[M: CameraModel, S: SingleRotation](
        self, mesh: TriangleMesh, views: Sequence[TextureView[M, S]], labels: Int64Array
    ) -> Float32Array:
        """
        Return the leveling offset of every face corner.

        See :meth:`ColorAdjuster.adjust`.
        """
        offsets = np.zeros((mesh.face_count, 3, 3), dtype=np.float32)
        labeled = np.flatnonzero(labels >= 0)
        if len(labeled) == 0:
            return offsets
        view_count = len(views)
        corners = mesh.faces[labeled]
        keys = corners * view_count + labels[labeled][:, None]
        unique_keys, corner_unknowns = np.unique(keys, return_inverse=True)
        corner_unknowns = corner_unknowns.reshape(-1, 3)
        count = len(unique_keys)
        ends, other_ends, differences = self._seam_ends(mesh, views, labels)
        if len(ends) == 0:
            return offsets
        first_seam = np.searchsorted(unique_keys, ends)
        second_seam = np.searchsorted(unique_keys, other_ends)
        first_edge = corner_unknowns.reshape(-1)
        second_edge = np.roll(corner_unknowns, -1, axis=1).reshape(-1)
        seam_count = len(first_seam)
        seams = self._operator(first_seam, second_seam, np.ones(seam_count), count)
        edges = self._operator(first_edge, second_edge, np.ones(len(first_edge)), count)
        smoothness = self.regularization * (edges.T @ edges) + self.damping * identity(
            count
        )
        seam_weights = np.ones(seam_count)
        solution = np.zeros((count, 3), dtype=np.float64)
        for _ in range(self.max_reweightings + 1):
            weighted = seams.T @ (seam_weights[:, None] * differences)
            system = (
                seams.T @ (seams.multiply(seam_weights[:, None])) + smoothness
            ).tocsc()
            # The system is symmetric positive definite: a symmetric ordering and
            # diagonal pivots keep the factor as sparse as a Cholesky factor.
            factor = splu(
                system,
                permc_spec="MMD_AT_PLUS_A",
                diag_pivot_thresh=0.0,
                options={"SymmetricMode": True},
            )
            solution = np.asarray(factor.solve(-weighted), dtype=np.float64)
            residuals = differences + seams @ solution
            norms = np.sqrt(np.sum(residuals**2, axis=1))
            previous = seam_weights
            seam_weights = np.minimum(
                1.0,
                np.divide(
                    self.huber_threshold,
                    norms,
                    out=np.ones_like(norms),
                    where=norms > 0.0,
                ),
            )
            if np.max(np.abs(seam_weights - previous)) <= self.weight_tolerance:
                break
        offsets[labeled] = solution[corner_unknowns].astype(np.float32)
        return offsets

    @staticmethod
    def _operator(
        first: Int64Array, second: Int64Array, weights: Float64Array, count: int
    ) -> csr_array:
        """Return the rows weight (e_first - e_second), (T, count)."""
        term = np.arange(len(first), dtype=np.int64)
        return coo_array(
            (
                np.concatenate([weights, -weights]),
                (np.concatenate([term, term]), np.concatenate([first, second])),
            ),
            shape=(len(first), count),
        ).tocsr()

    def _seam_ends[M: CameraModel, S: SingleRotation](
        self, mesh: TriangleMesh, views: Sequence[TextureView[M, S]], labels: Int64Array
    ) -> tuple[Int64Array, Int64Array, Float64Array]:
        """
        Return both unknown keys and the color difference at every seam edge end.

        A key is vertex * N + view. The difference is the color in the first view
        minus that in the second, averaged along the edge with weights that fall
        linearly away from the end.
        """
        view_count = len(views)
        pairs = mesh.face_adjacency.pairs
        first_labels, second_labels = labels[pairs[:, 0]], labels[pairs[:, 1]]
        is_seam = (
            (first_labels >= 0)
            & (second_labels >= 0)
            & np.not_equal(first_labels, second_labels)
        )
        pairs = pairs[is_seam]
        first_labels, second_labels = first_labels[is_seam], second_labels[is_seam]
        first_corners = mesh.faces[pairs[:, 0]]
        second_corners = mesh.faces[pairs[:, 1]]
        is_shared = np.any(
            np.equal(first_corners[:, :, None], second_corners[:, None, :]), axis=2
        )
        is_edge = np.equal(np.sum(is_shared, axis=1), 2)
        first_corners, is_shared = first_corners[is_edge], is_shared[is_edge]
        first_labels, second_labels = first_labels[is_edge], second_labels[is_edge]
        # The two shared corners, in the order they appear in the first face.
        order = np.argsort(~is_shared, axis=1, kind="stable")[:, :2]
        edge = np.take_along_axis(first_corners, order, axis=1)
        steps = (np.arange(self.samples_per_edge) + 0.5) / self.samples_per_edge
        start = mesh.vertices[edge[:, 0]]
        along = mesh.vertices[edge[:, 1]] - start
        points = start[:, None, :] + steps[None, :, None] * along[:, None, :]
        flat = points.reshape(-1, 3)
        sample_count = self.samples_per_edge
        first_colors = self._colors(views, flat, np.repeat(first_labels, sample_count))
        second_colors = self._colors(
            views, flat, np.repeat(second_labels, sample_count)
        )
        gaps = (first_colors - second_colors).reshape(-1, sample_count, 3)
        near_start = (1.0 - steps) / np.sum(1.0 - steps)
        near_end = steps / np.sum(steps)
        start_gaps = np.sum(near_start[None, :, None] * gaps, axis=1)
        end_gaps = np.sum(near_end[None, :, None] * gaps, axis=1)
        ends = np.concatenate([edge[:, 0], edge[:, 1]])
        first_views = np.concatenate([first_labels, first_labels])
        second_views = np.concatenate([second_labels, second_labels])
        return (
            ends * view_count + first_views,
            ends * view_count + second_views,
            np.concatenate([start_gaps, end_gaps]),
        )

    @staticmethod
    def _colors[M: CameraModel, S: SingleRotation](
        views: Sequence[TextureView[M, S]],
        points: Float64Array,
        point_views: Int64Array,
    ) -> Float64Array:
        """Return the color of every point in its view, (P, 3)."""
        colors = np.zeros((len(points), 3), dtype=np.float64)
        unique_views = np.unique(point_views)
        for position in range(len(unique_views)):
            index = unique_views.item(position)
            chosen = np.flatnonzero(np.equal(point_views, index))
            pixels, _ = views[index].to_corner_pixels(points[chosen])
            colors[chosen] = ImageSampler(views[index].image).sample(pixels)
        return colors
