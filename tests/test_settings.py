from __future__ import annotations

import math
from collections.abc import Callable

import pytest

from surface_reconstruction import (
    ColorTransferrer,
    ComponentFilter,
    PoissonParameters,
    SampleDistanceTrimmer,
    SurfaceExtractor,
)
from surface_reconstruction.texturing import (
    AlphaExpansionLabeler,
    CandidateFinder,
    GlobalLevelingColorAdjuster,
    MeshRasterizer,
    PngWriter,
    TextureAtlasBuilder,
)

ALLOWED: list[Callable[[], object]] = [
    lambda: ColorTransferrer(neighbor_count=1),
    lambda: ComponentFilter(min_area_ratio=0.0, min_face_count=1),
    lambda: ComponentFilter(min_area_ratio=1.0),
    lambda: SampleDistanceTrimmer(neighbor_count=1),
    lambda: SurfaceExtractor(depth=0, start_depth=0),
    lambda: PoissonParameters(
        max_depth=0,
        full_depth=0,
        screening_weight=0.0,
        scale=1.0,
        iterations=1,
        tolerance=0.0,
        check_interval=1,
    ),
    lambda: PoissonParameters(max_depth=16, full_depth=16),
    lambda: AlphaExpansionLabeler(
        smoothness_weight=0.0, max_cycles=0, cycle_tolerance=0.0
    ),
    lambda: CandidateFinder(min_cosine=-1.0, preferred_cosine=-1.0),
    lambda: CandidateFinder(preferred_cosine=1.0, depth_tolerance=0.0, border=0),
    lambda: CandidateFinder(luminance_weights=(0.0, 1.0, 0.0)),
    lambda: GlobalLevelingColorAdjuster(
        samples_per_edge=1,
        huber_threshold=math.inf,
        max_reweightings=0,
        weight_tolerance=0.0,
    ),
    lambda: MeshRasterizer(chunk_size=1, tile_size=1),
    lambda: PngWriter(0),
    lambda: PngWriter(9),
    lambda: TextureAtlasBuilder(page_size=3, padding=0, chunk_size=1),
    lambda: TextureAtlasBuilder(page_size=7, fallback_color=(0.0, 1.0, 0.0)),
]

REFUSED: list[Callable[[], object]] = [
    lambda: ColorTransferrer(neighbor_count=0),
    lambda: ColorTransferrer(width_ratio=0.0),
    lambda: ComponentFilter(min_area_ratio=-0.1),
    lambda: ComponentFilter(min_area_ratio=1.1),
    lambda: ComponentFilter(min_face_count=0),
    lambda: SampleDistanceTrimmer(max_ratio=0.0),
    lambda: SampleDistanceTrimmer(neighbor_count=0),
    lambda: SurfaceExtractor(start_depth=-1),
    lambda: SurfaceExtractor(depth=2, start_depth=3),
    lambda: PoissonParameters(max_depth=17),
    lambda: PoissonParameters(full_depth=-1),
    lambda: PoissonParameters(screening_weight=-0.1),
    lambda: PoissonParameters(iterations=0),
    lambda: PoissonParameters(tolerance=-0.1),
    lambda: PoissonParameters(check_interval=0),
    lambda: AlphaExpansionLabeler(max_cycles=-1),
    lambda: AlphaExpansionLabeler(cycle_tolerance=-0.1),
    lambda: CandidateFinder(min_cosine=1.0),
    lambda: CandidateFinder(preferred_cosine=1.1),
    lambda: CandidateFinder(depth_tolerance=-0.1),
    lambda: CandidateFinder(border=-1),
    lambda: CandidateFinder(luminance_weights=(0.0, 0.0, 0.0)),
    lambda: CandidateFinder(luminance_weights=(-0.1, 1.0, 1.0)),
    lambda: GlobalLevelingColorAdjuster(regularization=0.0),
    lambda: GlobalLevelingColorAdjuster(damping=0.0),
    lambda: GlobalLevelingColorAdjuster(samples_per_edge=0),
    lambda: GlobalLevelingColorAdjuster(huber_threshold=0.0),
    lambda: GlobalLevelingColorAdjuster(max_reweightings=-1),
    lambda: GlobalLevelingColorAdjuster(weight_tolerance=-0.1),
    lambda: MeshRasterizer(chunk_size=0),
    lambda: MeshRasterizer(cast_extent=0.0),
    lambda: MeshRasterizer(tile_size=0),
    lambda: PngWriter(-1),
    lambda: PngWriter(10),
    lambda: TextureAtlasBuilder(padding=-1),
    lambda: TextureAtlasBuilder(page_size=6),
    lambda: TextureAtlasBuilder(texel_scale=0.0),
    lambda: TextureAtlasBuilder(fallback_color=(0.0, 1.1, 0.0)),
    lambda: TextureAtlasBuilder(growth=1.0),
    lambda: TextureAtlasBuilder(chunk_size=0),
]


@pytest.mark.parametrize("build", ALLOWED)
def test_settings_at_the_ends_of_their_ranges_are_allowed(
    build: Callable[[], object],
) -> None:
    _ = build()


@pytest.mark.parametrize("build", REFUSED)
def test_settings_beyond_their_ranges_are_refused(
    build: Callable[[], object],
) -> None:
    with pytest.raises(ValueError, match="Invalid"):
        _ = build()
