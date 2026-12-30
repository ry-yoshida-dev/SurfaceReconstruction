from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from array_type import Float64Array, Int64Array
from camera_parameter import CameraModel
from rotation import SingleRotation

from ..device import Device
from ..precision import Precision
from .texture_view import TextureView
from .view_raster import ViewRaster

_FACE_BITS = 32
_FACE_MASK = (1 << _FACE_BITS) - 1


@dataclass(frozen=True)
class MeshRasterizer:
    """
    Z-buffer rendering of a mesh into the pixels of a view.

    Vertices are projected through the view's camera model, distortion included,
    and each face is filled as the flat triangle of its projected corners: a pixel
    belongs to it when the pixel center lies inside. Faces that cross behind the
    camera, wrap around a panorama, or project far outside the image are intersected with the pixel rays
    instead, so they still occlude: only with the rays of the image tiles whose
    cone of rays meets the bounding sphere of the face. The depth of a pixel is the
    exact distance along its ray, unprojected through the camera model, to the
    plane of the face.
    Every pixel keeps its nearest face; depth and face index are packed in one
    integer key, since positive 32-bit floats order as their bits do, so a single
    deterministic minimum resolves both, ties going to the lower face index. A
    second pass records, for every face, the largest ratio of its depth to the
    nearest depth over the pixels it covers: one for a face in front everywhere.

    Parameters
    ----------
    device : Device, default Device.AUTO
        Device to render on.
    precision : Precision, default Precision.SINGLE
        Floating-point precision of the pixel arithmetic; depths are kept as
        32-bit floats.
    chunk_size : int, default 2**24
        Pixel candidates processed at once; it bounds the memory. The covered
        pixels of the first pass are kept for the second while they number at
        most this many.
    cast_extent : float, default 4.0
        Faces with a corner projected farther than this many times the image
        width plus height from the origin are found by casting the pixel rays at
        them instead, as are faces with corners outside the camera model's domain,
        such as behind a pinhole camera.
    tile_size : int, default 16
        Side in pixels of the tiles whose ray cones cull the cast faces.

    Raises
    ------
    ValueError
        If the chunk size is below one.
    """

    device: Device = Device.AUTO
    precision: Precision = Precision.SINGLE
    chunk_size: int = 1 << 24
    cast_extent: float = 4.0
    tile_size: int = 16

    def __post_init__(self) -> None:
        """Validate the chunk size."""
        if self.chunk_size < 1:
            raise ValueError("Invalid chunk size: at least one.")
        if not self.cast_extent > 0.0:
            raise ValueError("Invalid cast extent: it must be positive.")
        if self.tile_size < 1:
            raise ValueError("Invalid tile size: at least one pixel.")

    def rasterize[M: CameraModel, S: SingleRotation](
        self, view: TextureView[M, S], vertices: Float64Array, faces: Int64Array
    ) -> ViewRaster:
        """
        Render the faces of a mesh in a view.

        Parameters
        ----------
        view : TextureView
            View to render into.
        vertices : Float64Array
            Vertex positions, (V, 3).
        faces : Int64Array
            Vertex indices of every triangle, (F, 3), fewer than 2^31.

        Returns
        -------
        ViewRaster
            The nearest face and its distance at every pixel.

        Raises
        ------
        ValueError
            If there are 2^31 faces or more.
        """
        if len(faces) >= 1 << 31:
            raise ValueError("Invalid faces: fewer than 2^31 are supported.")
        device = self.device.resolve()
        dtype = self.precision.on(device)
        height, width = view.height, view.width
        pixels, is_projected = view.to_corner_pixels(vertices)
        distances = np.sqrt(np.sum((vertices - view.camera_center) ** 2, axis=1))
        corner_valid = is_projected[faces]
        is_away = np.all(distances[faces] > 0.0, axis=1)
        is_whole = np.all(corner_valid, axis=1)
        face_pixels = pixels[faces]
        # Faces far beyond the image would lose the precision of their edge tests.
        reach = self.cast_extent * (width + height)
        is_huge = np.any(
            np.abs(np.where(corner_valid[:, :, None], face_pixels, 0.0)) > reach,
            axis=(1, 2),
        )
        is_drawn = np.logical_and(
            np.logical_and(is_whole, ~is_huge),
            ~view.is_wrapped(vertices, faces, pixels),
        )
        drawn = np.flatnonzero(is_away & is_drawn)
        # A face may cross the image although no corner of it projects validly.
        cast = np.flatnonzero(is_away & ~is_drawn)
        cast_triangles = torch.as_tensor(
            vertices[faces[cast]] - view.camera_center, dtype=dtype, device=device
        )
        cast_ids = torch.as_tensor(cast, device=device)
        corners = torch.as_tensor(pixels[faces[drawn]], dtype=dtype, device=device)
        relative = vertices[faces[drawn]] - view.camera_center
        normals = np.cross(
            relative[:, 1] - relative[:, 0], relative[:, 2] - relative[:, 0]
        )
        # Ray t d meets the plane n . x = n . a where t = (n . a) / (n . d).
        planes = torch.as_tensor(
            np.concatenate(
                [normals, np.sum(normals * relative[:, 0], axis=1, keepdims=True)],
                axis=1,
            ),
            dtype=dtype,
            device=device,
        )
        directions = self._directions(view, dtype, device)
        tile_pixels, pair_faces, pair_tiles = self._cast_pairs(
            directions, height, width, cast_triangles
        )
        # A last NaN ray stands for the pixels of the tiles beyond the image.
        padded_directions = torch.cat(
            [directions, torch.full((1, 3), torch.nan, dtype=dtype, device=device)]
        )
        face_ids = torch.as_tensor(drawn, device=device)
        lower = torch.ceil(torch.amin(corners, dim=1) - 0.5).to(torch.int64)
        upper = torch.floor(torch.amax(corners, dim=1) - 0.5).to(torch.int64)
        limits = torch.tensor([width - 1, height - 1], device=device)
        lower = torch.clamp(lower, min=0)
        upper = torch.minimum(upper, limits)
        spans = torch.clamp(upper - lower + 1, min=0)
        counts = spans[:, 0] * spans[:, 1]
        ends = np.asarray(torch.cumsum(counts, dim=0).cpu().numpy(), dtype=np.int64)
        chunks: list[tuple[int, int]] = []
        start = 0
        while start < len(drawn):
            first_end = ends.item(start - 1) if start > 0 else 0
            stop = int(np.searchsorted(ends, first_end + self.chunk_size, "right"))
            stop = max(stop, start + 1)
            chunks.append((start, stop))
            start = stop
        group = max(1, self.chunk_size // self.tile_size**2)
        pair_count = len(pair_faces)
        cast_chunks = [
            (start, min(start + group, pair_count))
            for start in range(0, pair_count, group)
        ]

        def fragments(start: int, stop: int, is_cast: bool) -> tuple[torch.Tensor, ...]:
            """Return the face, pixel, and depth of the covered pixels of a chunk."""
            if is_cast:
                faces_of = pair_faces[start:stop]
                pixels_of = tile_pixels[pair_tiles[start:stop]]
                return self._cast_fragments(
                    padded_directions[pixels_of],
                    pixels_of,
                    cast_triangles[faces_of],
                    cast_ids[faces_of],
                )
            return self._fragments(
                width,
                directions,
                corners[start:stop],
                planes[start:stop],
                face_ids[start:stop],
                lower[start:stop],
                spans[start:stop],
                counts[start:stop],
            )

        empty = torch.iinfo(torch.int64).max
        keys = torch.full((height * width,), empty, device=device)
        every = [(start, stop, False) for start, stop in chunks] + [
            (start, stop, True) for start, stop in cast_chunks
        ]
        # Fragments of the first pass, kept for the second while they fit a chunk.
        kept: list[tuple[torch.Tensor, ...]] = []
        kept_size = 0
        for start, stop, is_cast_chunk in every:
            ids, index, depth = fragments(start, stop, is_cast_chunk)
            kept_size += len(ids)
            if kept_size <= self.chunk_size:
                kept.append((ids, index, depth))
            depth_bits = depth.view(torch.int32).to(torch.int64)
            key = torch.bitwise_or(
                torch.bitwise_left_shift(depth_bits, _FACE_BITS), ids
            )
            _ = keys.scatter_reduce_(0, index, key, reduce="amin")
        is_seen = keys != empty
        depth_bits = torch.bitwise_right_shift(keys, _FACE_BITS).to(torch.int32)
        nearest = torch.where(is_seen, depth_bits.view(torch.float32), torch.inf)
        occlusion = torch.zeros(len(faces), dtype=torch.float32, device=device)
        for position, (start, stop, is_cast_chunk) in enumerate(every):
            ids, index, depth = (
                kept[position]
                if position < len(kept)
                else fragments(start, stop, is_cast_chunk)
            )
            _ = occlusion.scatter_reduce_(0, ids, depth / nearest[index], reduce="amax")
        depth = nearest.reshape(height, width)
        face_index = torch.where(
            is_seen, torch.bitwise_and(keys, _FACE_MASK), -1
        ).reshape(height, width)
        return ViewRaster(face_index=face_index, depth=depth, occlusion=occlusion)

    @staticmethod
    def _directions[M: CameraModel, S: SingleRotation](
        view: TextureView[M, S], dtype: torch.dtype, device: torch.device
    ) -> torch.Tensor:
        """Return the ray direction of every pixel, NaN where invalid, (H * W, 3)."""
        directions = torch.empty(
            (view.height, view.width, 3), dtype=dtype, device=device
        )
        block = max(1, (1 << 20) // max(view.width, 1))
        for start in range(0, view.height, block):
            rows, is_valid = view.pixel_rays(slice(start, start + block))
            rows = np.where(is_valid[:, :, None], rows, np.nan)
            directions[start : start + len(rows)] = torch.as_tensor(
                rows, dtype=dtype, device=device
            )
        return directions.reshape(-1, 3)

    def _cast_pairs(
        self,
        directions: torch.Tensor,
        height: int,
        width: int,
        triangles: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Return the pixels of every tile and the (face, tile) pairs to cast.

        A tile's rays lie in the cone about their mean direction whose half angle
        reaches the farthest of them; a face can meet a ray of the tile only if its
        bounding sphere meets that cone. Faces are first held against the cone of all
        rays, which most faces behind the camera miss. Tile pixels beyond the image
        are H * W.
        """
        device = directions.device
        size = self.tile_size
        rows, columns = -(-height // size), -(-width // size)
        offsets = torch.arange(size, device=device)
        y = (torch.arange(rows, device=device)[:, None] * size + offsets)[
            :, None, :, None
        ]
        x = (torch.arange(columns, device=device)[:, None] * size + offsets)[
            None, :, None, :
        ]
        is_pixel = (y < height) & (x < width)
        tile_pixels = torch.where(is_pixel, y * width + x, height * width).reshape(
            rows * columns, size * size
        )
        empty = torch.zeros(0, dtype=torch.int64, device=device)
        if len(triangles) == 0:
            return tile_pixels, empty, empty
        padded = torch.cat([directions, torch.full_like(directions[:1], torch.nan)])
        axes, half_angles = self._cones(padded[tile_pixels])
        image_axis, image_half_angle = self._cones(directions[None])
        centers = torch.mean(triangles, dim=1)
        radii = torch.amax(
            torch.sqrt(torch.sum((triangles - centers[:, None]) ** 2, dim=2)), dim=1
        )
        distances = torch.sqrt(torch.sum(centers**2, dim=1))
        is_around = distances <= radii
        spread = torch.arcsin(
            torch.clamp(radii / torch.clamp(distances, min=1e-30), max=1.0)
        )
        toward = centers / torch.clamp(distances, min=1e-30)[:, None]

        def meets(
            faces: torch.Tensor, axes: torch.Tensor, half_angles: torch.Tensor
        ) -> torch.Tensor:
            """Return whether the spheres of faces meet cones, (faces, cones)."""
            angles = torch.arccos(torch.clamp(toward[faces] @ axes.T, -1.0, 1.0))
            return (angles - spread[faces, None] <= half_angles) | (
                is_around[faces, None] & torch.isfinite(half_angles)
            )

        every = torch.arange(len(triangles), device=device)
        near = every[meets(every, image_axis, image_half_angle)[:, 0]]
        tile_count = rows * columns
        faces_found: list[torch.Tensor] = [empty]
        tiles_found: list[torch.Tensor] = [empty]
        block = max(1, self.chunk_size // tile_count)
        for start in range(0, len(near), block):
            chosen = near[start : start + block]
            face, tile = torch.nonzero(meets(chosen, axes, half_angles), as_tuple=True)
            faces_found.append(chosen[face])
            tiles_found.append(tile)
        return tile_pixels, torch.cat(faces_found), torch.cat(tiles_found)

    @staticmethod
    def _cones(rays: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Return the cones that hold groups of rays, (G, R, 3), NaN where invalid.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            Axes, (G, 3), and half angles, (G,); -inf for a group without rays.
        """
        units = torch.nn.functional.normalize(rays, dim=2)
        is_ray = torch.isfinite(units).all(dim=2)
        units = torch.where(is_ray[:, :, None], units, 0.0)
        axes = torch.nn.functional.normalize(torch.sum(units, dim=1), dim=1)
        cosines = torch.where(is_ray, torch.sum(units * axes[:, None], dim=2), 2.0)
        # A margin for rounding.
        half_angles = torch.where(
            torch.any(is_ray, dim=1),
            torch.arccos(torch.clamp(torch.amin(cosines, dim=1), -1.0, 1.0)) + 1e-4,
            -torch.inf,
        )
        return axes, half_angles

    @staticmethod
    def _cast_fragments(
        rays: torch.Tensor,
        pixels: torch.Tensor,
        triangles: torch.Tensor,
        face_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Return the fragments of faces cast with the rays of tiles.

        Moeller-Trumbore intersection from the camera center of every face, (P, 3,
        3), with the rays of its tile, (P, R, 3), at pixels (P, R); rays outside the
        camera model's domain or the image are NaN and hit nothing.
        """
        a = triangles[:, None, 0]
        first = triangles[:, None, 1] - a
        second = triangles[:, None, 2] - a
        across = torch.cross(rays, second.expand_as(rays), dim=-1)
        determinant = torch.sum(first * across, dim=2)
        inverse = 1.0 / determinant
        toward = -a
        u = torch.sum(toward * across, dim=2) * inverse
        lever = torch.cross(toward, first, dim=-1)
        v = torch.sum(rays * lever, dim=2) * inverse
        depth = torch.sum(second * lever, dim=2) * inverse
        is_hit = (
            torch.isfinite(depth)
            & (depth > 0.0)
            & (u >= 0.0)
            & (v >= 0.0)
            & (u + v <= 1.0)
        )
        owner, ray = torch.nonzero(is_hit, as_tuple=True)
        return face_ids[owner], pixels[owner, ray], depth[owner, ray].to(torch.float32)

    @staticmethod
    def _fragments(
        width: int,
        directions: torch.Tensor,
        corners: torch.Tensor,
        planes: torch.Tensor,
        face_ids: torch.Tensor,
        lower: torch.Tensor,
        spans: torch.Tensor,
        counts: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the face, pixel index, and depth of every pixel a chunk covers."""
        device = corners.device
        total = int(torch.sum(counts).item())
        if total == 0:
            empty = torch.zeros(0, dtype=torch.int64, device=device)
            return empty, empty, torch.zeros(0, dtype=torch.float32, device=device)
        owner = torch.repeat_interleave(
            torch.arange(len(counts), device=device), counts, output_size=total
        )
        offsets = torch.cumsum(counts, dim=0) - counts
        local = torch.arange(total, device=device) - offsets[owner]
        columns = spans[owner, 0]
        x = lower[owner, 0] + local % columns
        y = lower[owner, 1] + torch.div(local, columns, rounding_mode="floor")
        a = corners[owner, 0]
        to_b = corners[owner, 1] - a
        to_c = corners[owner, 2] - a
        to_p = torch.stack([x, y], dim=1).to(corners.dtype) + 0.5 - a
        area = to_b[:, 0] * to_c[:, 1] - to_b[:, 1] * to_c[:, 0]
        weight_b = (to_p[:, 0] * to_c[:, 1] - to_p[:, 1] * to_c[:, 0]) / area
        weight_c = (to_b[:, 0] * to_p[:, 1] - to_b[:, 1] * to_p[:, 0]) / area
        weight_a = 1.0 - weight_b - weight_c
        is_inside = (
            (area != 0.0) & (weight_a >= 0.0) & (weight_b >= 0.0) & (weight_c >= 0.0)
        )
        inside = torch.nonzero(is_inside).reshape(-1)
        owner = owner[inside]
        index = y[inside] * width + x[inside]
        plane = planes[owner]
        depth = plane[:, 3] / torch.sum(plane[:, :3] * directions[index], dim=1)
        is_hit = torch.isfinite(depth) & (depth > 0.0)
        return (
            face_ids[owner[is_hit]],
            index[is_hit],
            depth[is_hit].to(torch.float32),
        )
