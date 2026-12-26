from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from array_type import BoolArray, Float32Array, Float64Array, Int64Array, UInt8Array
from camera_parameter import CameraModel
from rotation import SingleRotation
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components

from ..mesh.triangle_mesh import TriangleMesh
from .image_sampler import ImageSampler
from .rectangle_packer import RectanglePacker
from .rectangle_packers.max_rects import MaxRectsPacker
from .texture_view import TextureView
from .textured_mesh import TexturedMesh


@dataclass(frozen=True)
class TextureAtlasBuilder:
    """
    Texture atlas of the patches that each view textures.

    The faces that share an edge and a view form a chart, whose texture is the
    region of the view's image under its projected faces, at the image resolution
    times the texel scale (less for a chart too large for a page). Charts are
    padded, packed on pages, and baked texel by texel: each texel center inside a
    face reads the view bilinearly, exactly a pixel at full scale, and adds the
    color offsets of the face corners at its barycentric coordinates. The padding
    repeats the border texels outward so that filtering does not bleed. Faces
    without a view share a patch of the fallback color.

    Parameters
    ----------
    page_size : int, default 4096
        Largest width and height of a page. Charts that fit on one smaller page
        are packed on the smallest square found; pages are cropped to their charts.
    padding : int, default 2
        Texels around every chart.
    texel_scale : float, default 1.0
        Texels per image pixel.
    fallback_color : tuple[float, float, float], default (0.5, 0.5, 0.5)
        RGB color in [0, 1] of the faces without a view.
    packer : RectanglePacker, default MaxRectsPacker()
        Placement of the charts on the pages.
    growth : float, default 1.125
        Factor by which the side of the single page grows while the charts do not
        fit.
    chunk_size : int, default 1 << 22
        Texel centers tested at once against the face bounding boxes; bounds the
        working memory of baking (about 200 bytes per texel center).

    Raises
    ------
    ValueError
        If a value is out of range.
    """

    page_size: int = 4096
    padding: int = 2
    texel_scale: float = 1.0
    fallback_color: tuple[float, float, float] = (0.5, 0.5, 0.5)
    packer: RectanglePacker = field(default_factory=MaxRectsPacker)
    growth: float = 1.125
    chunk_size: int = 1 << 22

    def __post_init__(self) -> None:
        """Validate the settings."""
        if self.padding < 0:
            raise ValueError("Invalid padding: it must be nonnegative.")
        if self.page_size < 2 * self.padding + 3:
            raise ValueError("Invalid page size: it must exceed twice the padding.")
        if not self.texel_scale > 0.0:
            raise ValueError("Invalid texel scale: it must be positive.")
        if not all(0.0 <= value <= 1.0 for value in self.fallback_color):
            raise ValueError("Invalid fallback color: channels must be in [0, 1].")
        if not self.growth > 1.0:
            raise ValueError("Invalid growth: it must exceed 1.")
        if self.chunk_size < 1:
            raise ValueError("Invalid chunk size: it must be positive.")

    def build[M: CameraModel, S: SingleRotation](
        self,
        mesh: TriangleMesh,
        views: Sequence[TextureView[M, S]],
        labels: Int64Array,
        offsets: Float32Array,
    ) -> TexturedMesh:
        """
        Bake the atlas of a labeled mesh.

        Parameters
        ----------
        mesh : TriangleMesh
            The mesh.
        views : Sequence[TextureView]
            Views of the mesh.
        labels : Int64Array
            View of every face, (F,), or -1.
        offsets : Float32Array
            Color offset of every face corner, (F, 3, 3).

        Returns
        -------
        TexturedMesh
            The mesh with its texture coordinates and pages.
        """
        faces = mesh.faces
        face_count = len(faces)
        if face_count == 0:
            return TexturedMesh(
                vertices=mesh.vertices,
                faces=faces,
                texture_coordinates=np.zeros((0, 3, 2), dtype=np.float64),
                face_pages=np.zeros(0, dtype=np.int64),
                pages=(),
            )
        charts, chart_views = self._charts(mesh, labels)
        chart_count = len(chart_views)
        pixels = np.zeros((face_count, 3, 2), dtype=np.float64)
        for index, view in enumerate(views):
            chosen = np.flatnonzero(np.equal(labels, index))
            if len(chosen) > 0:
                projected, _ = view.to_corner_pixels(
                    mesh.vertices[faces[chosen]].reshape(-1, 3)
                )
                pixels[chosen] = projected.reshape(-1, 3, 2)
        labeled = np.flatnonzero(charts >= 0)
        lower = np.full((chart_count, 2), np.inf)
        upper = np.full((chart_count, 2), -np.inf)
        for axis in range(2):
            np.minimum.at(
                lower[:, axis],
                charts[labeled],
                np.min(pixels[labeled, :, axis], axis=1),
            )
            np.maximum.at(
                upper[:, axis],
                charts[labeled],
                np.max(pixels[labeled, :, axis], axis=1),
            )
        extent = np.max(upper - lower, axis=1) * self.texel_scale
        room = self.page_size - 2 * self.padding - 2
        scales = self.texel_scale * np.minimum(
            1.0, np.divide(room, extent, out=np.ones_like(extent), where=extent > 0.0)
        )
        origins = np.floor(lower * scales[:, None]).astype(np.int64) - self.padding
        ends = np.ceil(upper * scales[:, None]).astype(np.int64) + self.padding
        sizes = np.minimum(np.maximum(ends - origins, 1), self.page_size)
        is_unlabeled = labels < 0
        fallback_size = 2 * self.padding + 1
        if np.any(is_unlabeled):
            sizes = np.concatenate([sizes, [[fallback_size, fallback_size]]])
        pages, positions = self._layout(sizes)
        page_count = int(np.max(pages, initial=-1)) + 1
        extents = np.zeros((page_count, 2), dtype=np.int64)
        np.maximum.at(extents, pages, positions + sizes)
        # Texel coordinates of every face corner on its page.
        texels = np.zeros((face_count, 3, 2), dtype=np.float64)
        face_charts = np.where(charts >= 0, charts, chart_count)
        face_pages = pages[face_charts] if face_count > 0 else np.zeros(0, np.int64)
        chart_shift = positions[:chart_count] - origins
        texels[labeled] = (
            pixels[labeled] * scales[charts[labeled], None, None]
            + chart_shift[charts[labeled], None, :]
        )
        if np.any(is_unlabeled):
            texels[is_unlabeled] = positions[chart_count] + self.padding + 0.5
        images: list[UInt8Array] = []
        for page in range(page_count):
            images.append(
                self._bake(
                    page,
                    extents.item(page, 0),
                    extents.item(page, 1),
                    views,
                    labels,
                    offsets,
                    texels,
                    pixels,
                    face_pages,
                    sizes,
                    positions,
                    pages,
                    chart_count,
                )
            )
        page_extents = extents[face_pages].astype(np.float64)
        coordinates = np.stack(
            [
                texels[:, :, 0] / page_extents[:, None, 0],
                1.0 - texels[:, :, 1] / page_extents[:, None, 1],
            ],
            axis=2,
        )
        return TexturedMesh(
            vertices=mesh.vertices,
            faces=faces,
            texture_coordinates=coordinates,
            face_pages=face_pages,
            pages=tuple(images),
        )

    def _layout(self, sizes: Int64Array) -> tuple[Int64Array, Int64Array]:
        """
        Pack the charts on one page as small as found, or on full pages.

        The page side starts at the square root of the total chart area and grows
        by the growth factor until the charts fit on one page or the side reaches the page
        size.
        """
        area = float(np.sum(np.prod(sizes, axis=1)))
        side = max(int(np.max(sizes)), math.ceil(math.sqrt(area)))
        while side < self.page_size:
            pages, positions = self.packer.pack(sizes, side)
            if not np.any(pages):
                return pages, positions
            side = max(side + 1, math.ceil(side * self.growth))
        return self.packer.pack(sizes, self.page_size)

    @staticmethod
    def _charts(
        mesh: TriangleMesh, labels: Int64Array
    ) -> tuple[Int64Array, Int64Array]:
        """Return the chart of every face, or -1, and the view of every chart."""
        pairs = mesh.face_adjacency.pairs
        first, second = pairs[:, 0], pairs[:, 1]
        is_joined = np.equal(labels[first], labels[second]) & (labels[first] >= 0)
        count = len(labels)
        graph = coo_array(
            (
                np.ones(int(np.count_nonzero(is_joined))),
                (first[is_joined], second[is_joined]),
            ),
            shape=(count, count),
        )
        _, components = connected_components(graph, directed=False)
        labeled = labels >= 0
        unique, charts = np.unique(components[labeled], return_inverse=True)
        result = np.full(count, -1, dtype=np.int64)
        result[labeled] = charts
        chart_views = np.zeros(len(unique), dtype=np.int64)
        chart_views[charts] = labels[labeled]
        return result, chart_views

    def _bake[M: CameraModel, S: SingleRotation](
        self,
        page: int,
        width: int,
        height: int,
        views: Sequence[TextureView[M, S]],
        labels: Int64Array,
        offsets: Float32Array,
        texels: Float64Array,
        pixels: Float64Array,
        face_pages: Int64Array,
        sizes: Int64Array,
        positions: Int64Array,
        pages: Int64Array,
        chart_count: int,
    ) -> UInt8Array:
        """Return the baked texture of one page, (H, W, 3)."""
        canvas = np.zeros((height, width, 3), dtype=np.float32)
        is_filled = np.zeros((height, width), dtype=np.bool_)
        owners = np.full((height, width), -1, dtype=np.int64)
        rectangles = np.flatnonzero(np.equal(pages, page))
        for position in range(len(rectangles)):
            rectangle = rectangles.item(position)
            x, y = positions.item(rectangle, 0), positions.item(rectangle, 1)
            w, h = sizes.item(rectangle, 0), sizes.item(rectangle, 1)
            owners[y : y + h, x : x + w] = rectangle
            if rectangle == chart_count:
                canvas[y : y + h, x : x + w] = self.fallback_color
                is_filled[y : y + h, x : x + w] = True
        on_page = np.flatnonzero(np.equal(face_pages, page) & (labels >= 0))
        corners = texels[on_page]
        limits = np.array([width - 1, height - 1], dtype=np.float64)
        lower = np.asarray(
            np.minimum(np.maximum(np.ceil(np.min(corners, axis=1) - 0.5), 0.0), limits),
            dtype=np.int64,
        )
        upper = np.asarray(
            np.minimum(np.floor(np.max(corners, axis=1) - 0.5), limits),
            dtype=np.int64,
        )
        spans = np.maximum(upper - lower + 1, 0)
        counts = spans[:, 0] * spans[:, 1]
        # Consecutive faces whose bounding boxes hold about chunk_size texel centers.
        groups = np.cumsum(counts) // self.chunk_size
        bounds = np.flatnonzero(np.diff(groups, prepend=-1, append=groups[-1:] + 1))
        bare: list[Int64Array] = [np.zeros(0, dtype=np.int64)]
        for position in range(len(bounds) - 1):
            chunk = slice(bounds.item(position), bounds.item(position + 1))
            bare.append(
                on_page[chunk][
                    self._fill(
                        canvas,
                        is_filled,
                        views,
                        labels,
                        offsets,
                        pixels,
                        on_page[chunk],
                        corners[chunk],
                        lower[chunk],
                        spans[chunk],
                        counts[chunk],
                    )
                ]
            )
        # A face that covers no texel center writes the texel of its centroid, if
        # no face covers that texel.
        bare_faces = np.concatenate(bare)
        last = np.array([width - 1, height - 1], dtype=np.int64)
        cells = np.minimum(
            np.maximum(
                np.asarray(np.floor(np.mean(texels[bare_faces], axis=1)), np.int64), 0
            ),
            last,
        )
        is_free = ~is_filled[cells[:, 1], cells[:, 0]]
        self._write(
            canvas,
            is_filled,
            views,
            labels,
            offsets,
            pixels,
            bare_faces[is_free],
            cells[is_free, 0],
            cells[is_free, 1],
            np.full((int(np.count_nonzero(is_free)), 3), 1.0 / 3.0),
        )
        self._dilate(canvas, is_filled, owners)
        return np.asarray(np.rint(np.clip(canvas, 0.0, 1.0) * 255.0), dtype=np.uint8)

    @staticmethod
    def _fill[M: CameraModel, S: SingleRotation](
        canvas: Float32Array,
        is_filled: BoolArray,
        views: Sequence[TextureView[M, S]],
        labels: Int64Array,
        offsets: Float32Array,
        pixels: Float64Array,
        faces: Int64Array,
        corners: Float64Array,
        lower: Int64Array,
        spans: Int64Array,
        counts: Int64Array,
    ) -> BoolArray:
        """
        Bake the texels whose centers lie inside a chunk of faces.

        Returns whether each face covers no texel center.
        """
        total = np.sum(counts, dtype=np.int64).item()
        owner = np.repeat(np.arange(len(faces)), counts)
        local = np.arange(total) - np.repeat(np.cumsum(counts) - counts, counts)
        columns = spans[owner, 0]
        x = lower[owner, 0] + local % columns
        y = lower[owner, 1] + local // columns
        a = corners[owner, 0]
        to_b = corners[owner, 1] - a
        to_c = corners[owner, 2] - a
        to_p = np.stack([x + 0.5, y + 0.5], axis=1) - a
        area = to_b[:, 0] * to_c[:, 1] - to_b[:, 1] * to_c[:, 0]
        is_proper = np.not_equal(area, 0.0)
        safe = np.where(is_proper, area, 1.0)
        weight_b = (to_p[:, 0] * to_c[:, 1] - to_p[:, 1] * to_c[:, 0]) / safe
        weight_c = (to_b[:, 0] * to_p[:, 1] - to_b[:, 1] * to_p[:, 0]) / safe
        weight_a = 1.0 - weight_b - weight_c
        is_inside = np.logical_and(
            np.logical_and(is_proper, weight_a >= 0.0),
            np.logical_and(weight_b >= 0.0, weight_c >= 0.0),
        )
        inside = np.flatnonzero(is_inside)
        owner, x, y = owner[inside], x[inside], y[inside]
        weights = np.stack(
            [weight_a[inside], weight_b[inside], weight_c[inside]], axis=1
        )
        is_bare = np.ones(len(faces), dtype=np.bool_)
        is_bare[owner] = False
        TextureAtlasBuilder._write(
            canvas,
            is_filled,
            views,
            labels,
            offsets,
            pixels,
            faces[owner],
            x,
            y,
            weights,
        )
        return is_bare

    @staticmethod
    def _write[M: CameraModel, S: SingleRotation](
        canvas: Float32Array,
        is_filled: BoolArray,
        views: Sequence[TextureView[M, S]],
        labels: Int64Array,
        offsets: Float32Array,
        pixels: Float64Array,
        face: Int64Array,
        x: Int64Array,
        y: Int64Array,
        weights: Float64Array,
    ) -> None:
        """Write texels at barycentric weights of their faces, (T, 3)."""
        # The image point of a texel: the same barycentric mix of the corner pixels.
        image_points = np.sum(weights[:, :, None] * pixels[face], axis=1)
        colors = np.sum(weights[:, :, None] * offsets[face], axis=1).astype(np.float32)
        face_labels = labels[face]
        unique_labels = np.unique(face_labels)
        for position in range(len(unique_labels)):
            index = unique_labels.item(position)
            chosen = np.flatnonzero(np.equal(face_labels, index))
            colors[chosen] += ImageSampler(views[index].image).sample(
                image_points[chosen]
            )
        canvas[y, x] = colors
        is_filled[y, x] = True

    def _dilate(
        self, canvas: Float32Array, is_filled: BoolArray, owners: Int64Array
    ) -> None:
        """Extend every chart's texels outward within its rectangle."""
        height, width = len(is_filled), int(np.size(is_filled, 1))
        flat_canvas = canvas.reshape(-1, 3)
        flat_filled = is_filled.reshape(-1)
        flat_owners = owners.reshape(-1)
        pending = np.flatnonzero(~flat_filled & (flat_owners >= 0))
        for _ in range(self.padding + 1):
            if len(pending) == 0:
                break
            rows, columns = np.divmod(pending, width)
            pending_owners = flat_owners[pending]
            sums = np.zeros((len(pending), 3), dtype=np.float32)
            counts = np.zeros(len(pending), dtype=np.float32)
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                row, column = rows + dy, columns + dx
                is_inside = np.logical_and(
                    np.logical_and(row >= 0, row < height),
                    np.logical_and(column >= 0, column < width),
                )
                # Outside the page, a texel is its own (unfilled) neighbor.
                neighbors = np.where(is_inside, row * width + column, pending)
                is_source = np.logical_and(
                    flat_filled[neighbors],
                    np.equal(flat_owners[neighbors], pending_owners),
                )
                sums += flat_canvas[neighbors] * is_source[:, None]
                counts += is_source
            is_new = counts > 0.0
            reached = pending[is_new]
            flat_canvas[reached] = sums[is_new] / counts[is_new, None]
            flat_filled[reached] = True
            pending = pending[~is_new]
