from __future__ import annotations

import math
import struct
import zlib
from pathlib import Path

import numpy as np
import pytest
from array_type import NumericArray
from camera_parameter import (
    EquirectangularCameraModel,
    PixelOrigin,
    RadialTangentialCameraModel,
    SingleCameraParameter,
    SingleIntrinsic,
)

from surface_reconstruction import (
    ColorAdjustment,
    Device,
    FaceAdjacency,
    GradientOperator,
    MeshTexturer,
    PoissonParameters,
    RectanglePacking,
    ScreenedPoisson,
    SurfaceExtractor,
    TextureView,
    TriangleMesh,
    ViewSelection,
)
from surface_reconstruction.texturing import (
    AlphaExpansionLabeler,
    CandidateFinder,
    DataTerm,
    GlobalLevelingColorAdjuster,
    IdentityColorAdjuster,
    ImageSampler,
    MeshRasterizer,
    PngWriter,
    TextureAtlasBuilder,
    TexturedMesh,
    ViewCandidates,
)

from .photographs import PinholeView, look_at, pattern, photographs
from .surfaces import middle, sphere

CPU_FINDER = CandidateFinder(rasterizer=MeshRasterizer(device=Device.CPU))


def square(size: float, height: float) -> TriangleMesh:
    """Return a square of the plane z = height, centered on the z-axis, facing up."""
    half = 0.5 * size
    vertices = np.array(
        [
            [-half, -half, height],
            [half, -half, height],
            [half, half, height],
            [-half, half, height],
        ]
    )
    return TriangleMesh(vertices, np.array([[0, 1, 2], [0, 2, 3]]))


def overhead_view(width: int = 320, height: int = 240) -> PinholeView:
    """Return a blank view from (0, 0, 2) looking down, with a focal of 300."""
    camera = look_at(np.array([0.0, 0.0, 2.0]), np.zeros(3), width, height, 300.0)
    return TextureView(image=np.zeros((height, width, 3), np.uint8), camera=camera)


def textured_sphere() -> tuple[TriangleMesh, list[PinholeView]]:
    """Return a reconstructed unit sphere and its photographs."""
    samples = sphere(8000, 1.0, np.zeros(3), seed=0)
    function = ScreenedPoisson(
        PoissonParameters(max_depth=5, device=Device.CPU)
    ).reconstruct(samples)
    mesh = SurfaceExtractor().extract(function)
    return mesh, photographs(mesh, 8)


def sample_texture(textured: TexturedMesh) -> np.ndarray:
    """Return the texture color at the centroid of every face, (F, 3)."""
    colors = np.zeros((textured.face_count, 3))
    centers = np.mean(textured.texture_coordinates, axis=1)
    for index, page in enumerate(textured.pages):
        chosen = np.flatnonzero(np.equal(textured.face_pages, index))
        height, width = len(page), int(np.size(page, 1))
        positions = np.stack(
            [centers[chosen, 0] * width, (1.0 - centers[chosen, 1]) * height], axis=1
        )
        colors[chosen] = ImageSampler(page).sample(positions)
    return colors


def test_rasterizer_depth_and_coverage() -> None:
    view = overhead_view()
    raster = MeshRasterizer(device=Device.CPU).rasterize(
        view, square(1.0, 0.0).vertices, square(1.0, 0.0).faces
    )
    faces = raster.face_index.numpy()
    # A unit square two units away under a focal of 300 covers 150 x 150 pixels.
    assert np.count_nonzero(faces >= 0) == 150 * 150
    np.testing.assert_array_equal(np.unique(faces), [-1, 0, 1])
    # Pixel (160, 120) looks half a pixel off the axis in x and in y.
    expected = math.sqrt(4.0 + 2.0 * (2.0 * 0.5 / 300.0) ** 2)
    assert float(raster.depth[120, 160]) == pytest.approx(expected, rel=1e-6)
    assert np.all(np.isinf(raster.depth.numpy()[faces < 0]))


def test_occluded_faces_are_not_candidates() -> None:
    near, far = square(0.4, 0.5), square(2.0, 0.0)
    mesh = TriangleMesh(
        np.concatenate([near.vertices, far.vertices]),
        np.concatenate([near.faces, far.faces + 4]),
    )
    candidates = CPU_FINDER.find(mesh, [overhead_view(640, 480)])
    # The near square hides the middle of the far one, whose faces span it.
    np.testing.assert_array_equal(candidates.faces, [0, 1])
    with pytest.raises(ValueError, match="depth tolerance"):
        _ = CandidateFinder(depth_tolerance=-1.0)


def test_occluder_crossing_behind_the_camera_hides_faces() -> None:
    camera = look_at(np.zeros(3), np.array([10.0, 0.0, 0.0]), 200, 150, 150.0)
    view = TextureView(image=np.zeros((150, 200, 3), np.uint8), camera=camera)
    wall = np.array(
        [[10.0, -3.0, -3.0], [10.0, 3.0, -3.0], [10.0, 3.0, 3.0], [10.0, -3.0, 3.0]]
    )
    # A slab from behind the camera to just before the wall, across the view.
    slab = np.array(
        [[-5.0, 0.45, -5.0], [-5.0, 0.45, 5.0], [9.0, -0.25, 5.0], [9.0, -0.25, -5.0]]
    )
    mesh = TriangleMesh(
        np.concatenate([wall, slab]),
        np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7]]),
    )
    raster = MeshRasterizer(device=Device.CPU).rasterize(
        view, mesh.vertices, mesh.faces
    )
    assert np.count_nonzero(raster.face_index.numpy() >= 2) > 0
    # Culling by tiles finds what casting every pixel ray at every face does.
    whole = MeshRasterizer(device=Device.CPU, tile_size=256).rasterize(
        view, mesh.vertices, mesh.faces
    )
    np.testing.assert_array_equal(raster.face_index.numpy(), whole.face_index.numpy())
    faces, _, _ = CPU_FINDER.view_candidates(mesh, view, raster)
    assert not np.any(faces < 2)


def test_faces_beyond_a_lens_domain_still_occlude() -> None:
    # The radial map turns back at a radius that every corner of the wall exceeds.
    pose = overhead_view().camera.extrinsic
    camera = SingleCameraParameter(
        intrinsic=SingleIntrinsic(
            camera_model=RadialTangentialCameraModel.create(
                fx=300.0, fy=300.0, cx=159.5, cy=119.5, k1=-0.25
            ),
            image_size=np.array([320, 240]),
            pixel_origin=PixelOrigin.CENTER,
        ),
        extrinsic=pose,
    )
    view = TextureView(image=np.zeros((240, 320, 3), np.uint8), camera=camera)
    wall = square(20.0, 0.0)
    _, is_valid = view.to_corner_pixels(wall.vertices)
    assert not np.any(is_valid)
    raster = MeshRasterizer(device=Device.CPU).rasterize(
        view, wall.vertices, wall.faces
    )
    assert np.count_nonzero(raster.face_index.numpy() >= 0) > 0.99 * 320 * 240


def test_panoramas_do_not_smear_faces_across_the_image() -> None:
    camera = SingleCameraParameter(
        intrinsic=SingleIntrinsic(
            camera_model=EquirectangularCameraModel.from_image_size(
                width=256, height=128, corner_offset=-0.5
            ),
            image_size=np.array([256, 128]),
            pixel_origin=PixelOrigin.CENTER,
        ),
        extrinsic=look_at(
            np.zeros(3), np.array([1.0, 0.0, 0.0]), 256, 128, 1.0
        ).extrinsic,
    )
    view = TextureView(image=np.zeros((128, 256, 3), np.uint8), camera=camera)
    # A square two units behind the camera, facing it, and a wall ahead of it.
    y, z = np.array([-0.5, 0.5, 0.5, -0.5]), np.array([-0.5, -0.5, 0.5, 0.5])
    behind = np.stack([np.full(4, -2.0), y, z], axis=1)
    ahead = np.stack([np.full(4, 3.0), y, z], axis=1)
    mesh = TriangleMesh(
        np.concatenate([behind, ahead]),
        np.array([[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6]]),
    )
    pixels, _ = view.to_corner_pixels(mesh.vertices)
    np.testing.assert_array_equal(
        view.is_wrapped(mesh.vertices, mesh.faces, pixels), [True, True, False, False]
    )
    raster = MeshRasterizer(device=Device.CPU).rasterize(
        view, mesh.vertices, mesh.faces
    )

    is_behind = np.isin(raster.face_index.numpy(), [0, 1])
    seen = np.nonzero(is_behind)[1]
    # The square spans 14 degrees to either side of the seam.
    assert len(seen) > 0
    assert np.all((seen < 11) | (seen >= 245))
    faces, _, _ = CPU_FINDER.view_candidates(mesh, view, raster)
    np.testing.assert_array_equal(faces, [2, 3])


@pytest.mark.parametrize("elevation", [60.0, 20.0])
def test_grazing_views_see_whole_planes(elevation: float) -> None:
    count = 20
    grid = np.linspace(-0.5, 0.5, count + 1)
    x, y = np.meshgrid(grid, grid)
    vertices = np.stack([x.ravel(), y.ravel(), np.zeros(x.size)], axis=1)
    corner = (np.arange(count)[:, None] * (count + 1) + np.arange(count)).ravel()
    faces = np.concatenate(
        [
            np.stack([corner, corner + 1, corner + count + 2], axis=1),
            np.stack([corner, corner + count + 2, corner + count + 1], axis=1),
        ]
    )
    mesh = TriangleMesh(vertices, faces)
    angle = math.radians(elevation)
    center = np.array([3.0 * math.cos(angle), 0.0, 3.0 * math.sin(angle)])
    camera = look_at(center, np.zeros(3), 200, 150, 160.0)
    view = TextureView(image=np.zeros((150, 200, 3), np.uint8), camera=camera)
    raster = MeshRasterizer(device=Device.CPU).rasterize(view, vertices, faces)
    found, _, _ = CPU_FINDER.view_candidates(mesh, view, raster)
    assert len(found) == len(faces)


def test_data_terms_prefer_close_views() -> None:
    mesh = square(1.0, 0.0)
    views = [overhead_view()]
    farther = look_at(np.array([0.0, 0.0, 4.0]), np.zeros(3), 320, 240, 300.0)
    textured = np.full((240, 320, 3), 128, np.uint8)
    textured[::2] = 0
    views = [
        TextureView(image=textured, camera=views[0].camera),
        TextureView(image=textured, camera=farther),
    ]
    for term in DataTerm:
        candidates = CandidateFinder(
            data_term=term, rasterizer=MeshRasterizer(device=Device.CPU)
        ).find(mesh, views)
        np.testing.assert_array_equal(candidates.best_views(), [0, 0])


def test_face_adjacency() -> None:
    tetrahedron = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]])
    pairs = FaceAdjacency.from_faces(tetrahedron, 4).pairs
    assert len(pairs) == 6
    np.testing.assert_array_equal(
        np.unique(pairs, axis=0), [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]]
    )


def test_view_selection_trades_seams_for_quality() -> None:
    mesh, views = textured_sphere()
    candidates = CPU_FINDER.find(mesh, views)
    adjacency = FaceAdjacency.from_faces(mesh.faces, mesh.vertex_count)
    labels = {
        method: method.build().label(candidates, adjacency) for method in ViewSelection
    }
    for chosen in labels.values():
        has_label = chosen >= 0
        np.testing.assert_array_equal(
            has_label,
            candidates.face_maxima() >= 0.0
            if False
            else np.bincount(candidates.faces, minlength=mesh.face_count) > 0,
        )
        keys = candidates.faces * len(views) + candidates.views
        labeled = np.flatnonzero(has_label)
        assert np.all(np.isin(labeled * len(views) + chosen[labeled], keys))

    def seams(chosen: np.ndarray) -> int:
        """Return the number of adjacent pairs with different views."""
        return int(
            np.count_nonzero(
                np.not_equal(
                    chosen[adjacency.pairs[:, 0]], chosen[adjacency.pairs[:, 1]]
                )
            )
        )

    assert seams(labels[ViewSelection.ALPHA_EXPANSION]) < 0.3 * seams(
        labels[ViewSelection.BEST_VIEW]
    )
    with pytest.raises(ValueError, match="smoothness"):
        _ = AlphaExpansionLabeler(smoothness_weight=-1.0)


def test_global_leveling_matches_views_across_seams() -> None:
    mesh, _ = textured_sphere()
    gains = [0.75, 1.2, 0.9, 1.1, 0.8, 1.25, 1.0, 0.85]
    views = photographs(mesh, 8, gains)
    candidates = CPU_FINDER.find(mesh, views)
    adjacency = FaceAdjacency.from_faces(mesh.faces, mesh.vertex_count)
    labels = ViewSelection.ALPHA_EXPANSION.build().label(candidates, adjacency)
    adjuster = GlobalLevelingColorAdjuster()
    ends, other_ends, gaps = adjuster._seam_ends(mesh, views, labels)  # pyright: ignore[reportPrivateUsage]
    offsets = adjuster.adjust(mesh, views, labels)
    assert offsets.shape == (mesh.face_count, 3, 3)
    # Offsets of every vertex and view, read back from the face corners.
    view_count = len(views)
    keys = (mesh.faces * view_count + labels[:, None]).reshape(-1)
    order = np.argsort(keys, kind="stable")
    corner_offsets = offsets.reshape(-1, 3)[order]
    first = corner_offsets[np.searchsorted(keys[order], ends)]
    second = corner_offsets[np.searchsorted(keys[order], other_ends)]
    before = middle(np.abs(gaps))
    after = middle(np.abs(gaps + first - second))
    assert after < 0.2 * before
    np.testing.assert_array_equal(
        IdentityColorAdjuster().adjust(mesh, views, labels), np.zeros_like(offsets)
    )


def test_texture_reproduces_the_photographed_pattern(tmp_path: Path) -> None:
    mesh, views = textured_sphere()
    for adjustment, tolerance in (
        (ColorAdjustment.NONE, 0.01),
        (ColorAdjustment.GLOBAL_LEVELING, 0.02),
    ):
        texturer = MeshTexturer(
            candidate_finder=CPU_FINDER, color_adjuster=adjustment.build()
        )
        textured = texturer.texture(mesh, views)
        assert textured.texture_coordinates.shape == (mesh.face_count, 3, 2)
        assert np.all(
            (textured.texture_coordinates >= 0.0)
            & (textured.texture_coordinates <= 1.0)
        )
        centroids = np.mean(mesh.vertices[mesh.faces], axis=1)
        errors = np.mean(np.abs(sample_texture(textured) - pattern(centroids)), axis=1)
        assert middle(errors) < tolerance
    path = tmp_path / "sphere.obj"
    textured.write_obj(path)
    lines = path.read_text().splitlines()
    assert sum(line.startswith("f ") for line in lines) == mesh.face_count
    assert sum(line.startswith("vt ") for line in lines) == 3 * mesh.face_count
    assert (tmp_path / "sphere.mtl").exists()
    assert (tmp_path / "sphere_0.png").exists()


def test_one_view_has_no_seams_to_level() -> None:
    image = np.full((240, 320, 3), 64, np.uint8)
    view = TextureView(image=image, camera=overhead_view().camera)
    textured = MeshTexturer(candidate_finder=CPU_FINDER).texture(
        square(0.5, 0.0), [view]
    )
    np.testing.assert_allclose(sample_texture(textured), 64 / 255, atol=1e-6)


def test_double_precision_images_score_on_every_device() -> None:
    image = np.random.default_rng(0).uniform(size=(240, 320, 3))
    view = TextureView(image=image, camera=overhead_view().camera)
    mesh = square(0.5, 0.0)
    np.testing.assert_allclose(
        CandidateFinder().find(mesh, [view]).scores,
        CPU_FINDER.find(mesh, [view]).scores,
        rtol=1e-4,
    )


def test_unseen_faces_take_the_fallback_color() -> None:
    mesh = square(1.0, 0.0)
    below = look_at(np.array([0.0, 0.0, -2.0]), np.zeros(3), 64, 48, 60.0)
    view = TextureView(image=np.zeros((48, 64, 3), np.uint8), camera=below)
    textured = MeshTexturer(
        candidate_finder=CPU_FINDER,
        atlas_builder=TextureAtlasBuilder(fallback_color=(0.2, 0.4, 0.6)),
    ).texture(mesh, [view])
    np.testing.assert_allclose(
        sample_texture(textured), [[0.2, 0.4, 0.6]] * 2, atol=1 / 255
    )


def test_faces_below_a_texel_keep_their_view_color() -> None:
    view = TextureView(
        image=np.full((240, 320, 3), 200, np.uint8), camera=overhead_view().camera
    )
    # A third of a pixel wide: no texel center falls inside either face.
    mesh = square(0.002, 0.0)
    textured = TextureAtlasBuilder().build(
        mesh, [view], np.array([0, 0]), np.zeros((2, 3, 3), np.float32)
    )
    np.testing.assert_allclose(sample_texture(textured), 200 / 255, atol=1 / 255)


def test_atlas_chunks_bake_the_same_pages() -> None:
    mesh, views = textured_sphere()
    labels = AlphaExpansionLabeler().label(
        CPU_FINDER.find(mesh, views), mesh.face_adjacency
    )
    offsets = np.zeros((mesh.face_count, 3, 3), np.float32)
    whole = TextureAtlasBuilder().build(mesh, views, labels, offsets)
    chunked = TextureAtlasBuilder(chunk_size=64).build(mesh, views, labels, offsets)
    assert len(whole.pages) == len(chunked.pages)
    for page, other in zip(whole.pages, chunked.pages, strict=True):
        np.testing.assert_array_equal(page, other)


def test_empty_mesh_textures_to_nothing() -> None:
    mesh = TriangleMesh(np.zeros((0, 3)), np.zeros((0, 3), np.int64))
    textured = MeshTexturer(candidate_finder=CPU_FINDER).texture(
        mesh, [overhead_view()]
    )
    assert textured.face_count == 0
    assert textured.pages == ()


@pytest.mark.parametrize("packing", list(RectanglePacking))
def test_packers_place_without_overlap(packing: RectanglePacking) -> None:
    rng = np.random.default_rng(3)
    sizes = np.stack([rng.integers(1, 120, 400), rng.integers(1, 120, 400)], axis=1)
    pages, positions = packing.build().pack(sizes, 512)
    assert np.all(positions >= 0) and np.all(positions + sizes <= 512)
    for page in range(int(np.max(pages)) + 1):
        canvas = np.zeros((512, 512), dtype=np.int64)
        placed = np.flatnonzero(np.equal(pages, page))
        for rank in range(len(placed)):
            index = placed.item(rank)
            x, y = positions.item(index, 0), positions.item(index, 1)
            w, h = sizes.item(index, 0), sizes.item(index, 1)
            canvas[y : y + h, x : x + w] += 1
        assert int(np.max(canvas)) <= 1


def test_png_round_trip() -> None:
    rng = np.random.default_rng(4)
    image = rng.integers(0, 256, size=(17, 23, 3), dtype=np.uint8)
    data = PngWriter().encode(image)
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    width, height = struct.unpack(">II", data[16:24])
    assert (width, height) == (23, 17)
    length = struct.unpack(">I", data[33:37])[0]
    raw = np.frombuffer(zlib.decompress(data[41 : 41 + length]), dtype=np.uint8)
    rows = raw.reshape(17, 1 + 23 * 3)
    decoded = rows[:, 1:].copy()
    for row in range(1, 17):
        assert rows[row, 0] == 2
        decoded[row] = decoded[row] + decoded[row - 1]
    np.testing.assert_array_equal(decoded.reshape(17, 23, 3), image)


def test_sampler_reads_pixel_centers_exactly() -> None:
    image = np.arange(4 * 5 * 3, dtype=np.uint8).reshape(4, 5, 3)
    sampler = ImageSampler(image)
    np.testing.assert_allclose(
        sampler.sample(np.array([[2.5, 1.5], [0.0, 0.0]])) * 255.0,
        image[[1, 0], [2, 0]].astype(np.float32),
        rtol=1e-6,
    )


def test_candidates_validation() -> None:
    with pytest.raises(ValueError, match="scores"):
        _ = ViewCandidates.from_faces(
            np.array([0]), np.array([0]), np.array([-1.0]), 1, 1
        )
    with pytest.raises(ValueError, match="out of range"):
        _ = ViewCandidates.from_faces(
            np.array([2]), np.array([0]), np.array([1.0]), 1, 1
        )


@pytest.mark.parametrize("operator", list(GradientOperator))
@pytest.mark.parametrize(
    ("image", "gain"),
    [
        (np.repeat(np.arange(240, dtype=np.uint8), 320).reshape(240, 320), 1.0),
        (np.repeat(np.arange(240) / 255.0, 320).reshape(240, 320), 1.0),
        (
            np.repeat(np.arange(240, dtype=np.uint8), 320).reshape(240, 320, 1)
            * np.array([1, 0, 0], dtype=np.uint8),
            0.25,
        ),
    ],
    ids=["bytes", "floats", "red"],
)
def test_gradients_are_summed_over_the_pixels_of_a_face(
    operator: GradientOperator, image: NumericArray, gain: float
) -> None:
    view = TextureView(image=image, camera=overhead_view().camera)
    finder = CandidateFinder(
        gradient_operator=operator,
        luminance_weights=(0.5, 1.0, 0.5),
        rasterizer=MeshRasterizer(device=Device.CPU),
    )
    scores = finder.find(square(1.0, 0.0), [view]).scores
    # The brightness grows by one level per row over the 150 x 150 pixels.
    assert float(np.sum(scores)) == pytest.approx(gain * 150 * 150 / 255.0, rel=1e-4)


def test_projected_areas_are_measured_in_pixels() -> None:
    finder = CandidateFinder(
        data_term=DataTerm.PROJECTED_AREA,
        rasterizer=MeshRasterizer(device=Device.CPU),
    )
    scores = finder.find(square(1.0, 0.0), [overhead_view()]).scores
    np.testing.assert_allclose(scores, [11_250.0, 11_250.0])


@pytest.mark.parametrize(("border", "count"), [(2, 0), (1, 2), (0, 2)])
def test_faces_near_the_image_border_need_a_narrow_border(
    border: int, count: int
) -> None:
    # The corners project 1.5 pixels inside the upper and lower image borders.
    mesh = square(1.58, 0.0)
    finder = CandidateFinder(
        border=border, rasterizer=MeshRasterizer(device=Device.CPU)
    )
    assert len(finder.find(mesh, [overhead_view()]).faces) == count


def test_sampler_interpolates_up_to_the_image_borders() -> None:
    rows = np.repeat(np.arange(5.0), 4).reshape(5, 4)
    columns = np.tile(np.arange(4.0), 5).reshape(5, 4)
    sampler = ImageSampler((2.0 * rows + columns) / 20.0)
    positions = np.array([[1.25, 4.0], [3.25, 3.9], [2.0, 0.75], [9.0, 9.0]])
    x = np.clip(positions[:, 0], 0.5, 3.5) - 0.5
    y = np.clip(positions[:, 1], 0.5, 4.5) - 0.5
    expected = np.repeat(((2.0 * y + x) / 20.0)[:, None], 3, axis=1)
    np.testing.assert_allclose(sampler.sample(positions), expected, rtol=1e-6)


def test_views_take_images_of_the_camera() -> None:
    camera = overhead_view(8, 6).camera
    view = TextureView(image=np.full((6, 8), 51, np.uint8), camera=camera)
    assert (view.height, view.width) == (6, 8)
    np.testing.assert_allclose(view.colors(), np.full((6, 8, 3), 0.2), rtol=1e-6)
    color = np.random.default_rng(0).uniform(size=(6, 8, 3))
    colored = TextureView(image=color, camera=camera)
    np.testing.assert_allclose(colored.colors(), color, rtol=1e-6)
    for image in (
        np.zeros((6, 8, 4), np.uint8),
        np.zeros((8, 6), np.uint8),
        np.full((6, 8), 1.01),
        np.full((6, 8), -0.01),
        np.full((6, 8), np.nan),
        np.zeros((6, 8), np.uint16),
    ):
        with pytest.raises(ValueError, match="Invalid image"):
            _ = TextureView(image=image, camera=camera)


def test_leveling_splits_the_difference_of_two_views() -> None:
    camera = overhead_view().camera
    views = [
        TextureView(image=np.full((240, 320, 3), level, np.uint8), camera=camera)
        for level in (100, 140)
    ]
    offsets = GlobalLevelingColorAdjuster().adjust(
        square(0.5, 0.0), views, np.array([0, 1])
    )
    np.testing.assert_allclose(offsets[:1], 20.0 / 255.0, rtol=0.01)
    np.testing.assert_allclose(offsets[1:], -20.0 / 255.0, rtol=0.01)


def test_charts_that_do_not_fit_one_page_go_on_further_pages() -> None:
    corners = square(0.3, 0.0)
    shifts = ((-0.3, -0.2), (0.3, -0.2), (-0.3, 0.2), (0.3, 0.2))
    mesh = TriangleMesh(
        np.concatenate([corners.vertices + [x, y, 0.0] for x, y in shifts]),
        np.concatenate([corners.faces + 4 * index for index in range(4)]),
    )
    image = np.full((240, 320, 3), 255, np.uint8)
    image[:, :160] = (255, 0, 0)
    view = TextureView(image=image, camera=overhead_view().camera)
    textured = MeshTexturer(
        candidate_finder=CPU_FINDER, atlas_builder=TextureAtlasBuilder(page_size=64)
    ).texture(mesh, [view])
    assert len(textured.pages) == 4
    assert all(max(page.shape) <= 64 for page in textured.pages)
    is_left = np.repeat([x < 0.0 for x, _ in shifts], 2)
    expected = np.where(is_left[:, None], [1.0, 0.0, 0.0], [1.0, 1.0, 1.0])
    np.testing.assert_allclose(sample_texture(textured), expected, atol=1e-6)


def test_png_refuses_what_is_no_color_image() -> None:
    for image in (
        np.zeros((4, 4), np.uint8),
        np.zeros((4, 4, 4), np.uint8),
        np.zeros((0, 4, 3), np.uint8),
    ):
        with pytest.raises(ValueError, match="nonempty"):
            _ = PngWriter().encode(image)


def test_candidates_need_one_view_and_score_per_face() -> None:
    zeros = np.zeros(2, np.int64)
    with pytest.raises(ValueError, match="one face, view, and score"):
        _ = ViewCandidates(zeros, zeros, np.ones(1), 1, 1)
    for faces, views in (([-1], [0]), ([0], [-1]), ([0], [1]), ([1], [0])):
        with pytest.raises(ValueError, match="out of range"):
            _ = ViewCandidates(np.array(faces), np.array(views), np.ones(1), 1, 1)


def test_coverage_does_not_depend_on_the_unit_of_length() -> None:
    scale = 1e-3
    camera = look_at(np.array([0.0, 0.0, 2.0 * scale]), np.zeros(3), 320, 240, 300.0)
    view = TextureView(image=np.zeros((240, 320, 3), np.uint8), camera=camera)
    mesh = square(scale, 0.0)
    raster = MeshRasterizer(device=Device.CPU).rasterize(
        view, mesh.vertices, mesh.faces
    )
    faces = raster.face_index.numpy()
    assert np.count_nonzero(faces >= 0) == 150 * 150
    assert float(raster.depth[120, 160]) == pytest.approx(2.0 * scale, rel=1e-4)


def test_views_keep_their_own_copy_of_the_image() -> None:
    image = np.zeros((6, 8, 3), np.uint8)
    view = TextureView(image=image, camera=overhead_view(8, 6).camera)
    image[:] = 255
    assert not np.any(view.image)
    assert not view.image.flags.writeable


def test_panorama_coverage_does_not_depend_on_the_unit_of_length() -> None:
    intrinsic = SingleIntrinsic(
        camera_model=EquirectangularCameraModel.from_image_size(
            width=256, height=128, corner_offset=-0.5
        ),
        image_size=np.array([256, 128]),
        pixel_origin=PixelOrigin.CENTER,
    )
    # The camera is at the origin, so scaling the mesh only changes the unit.
    extrinsic = look_at(np.zeros(3), np.array([1.0, 0.0, 0.0]), 256, 128, 1.0).extrinsic
    camera = SingleCameraParameter(intrinsic=intrinsic, extrinsic=extrinsic)
    view = TextureView(image=np.zeros((128, 256, 3), np.uint8), camera=camera)
    vertices = np.array(
        [[-2.0, -0.5, -0.5], [-2.0, 0.5, -0.5], [-2.0, 0.5, 0.5], [-2.0, -0.5, 0.5]]
    )
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    rasterizer = MeshRasterizer(device=Device.CPU)
    expected = rasterizer.rasterize(view, vertices, faces).face_index.numpy()
    small = rasterizer.rasterize(view, 1e-3 * vertices, faces).face_index.numpy()
    assert np.count_nonzero(expected >= 0) > 200
    np.testing.assert_array_equal(small, expected)
