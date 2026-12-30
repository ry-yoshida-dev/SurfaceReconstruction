# SurfaceReconstruction

## Overview

SurfaceReconstruction turns point clouds into triangle meshes, such as the dense points of [MultiViewStereo](https://github.com/ry-yoshida-dev/MultiViewStereo). Two meshing methods are available: screened Poisson reconstruction, from points with normals, gives smooth closed surfaces and copes with noise and gaps; Delaunay graph cut, from points with the cameras that saw them, keeps sharp detail and thin structures.

Screened Poisson reconstruction (Kazhdan and Hoppe, 2013) fits an indicator function whose gradient matches the sample normals and whose values at the samples agree. The function is a sum of quadratic B-splines over an adaptive octree: each sample sits at the finest depth whose cell holds enough samples, so sparse regions come out smoother, and the domain's faces are free boundaries, so open scenes need no closing surface. Every depth is stored as a sparse grid of 8^3 bricks; the normal equations are solved from coarse to fine with conjugate gradients, each depth correcting the coarser function, which enters exactly through the two-scale relation of the B-splines. Marching cubes then triangulates the cells that the surface crosses, found from coarse to fine and grown until no crossing is left open, so the mesh is watertight.

Delaunay graph cut (Labatut et al., 2009, as COLMAP implements it) labels every tetrahedron of the samples' Delaunay tetrahedralization inside or outside by a minimum cut. Each line of sight from a camera to a point it saw makes the facets it crosses costly to cut, less near the point, links the camera's cell to the outside, and links the cell just behind the point to the inside; a surface quality term favors facets whose two circumspheres are nearly tangent. Infinite cells beyond the convex hull, smoothed across hull edges, let lines of sight leave the hull and keep hull facets that no line of sight reaches in step with their neighbors. The surface is the facets between inside and outside, through the samples themselves; where it touches itself in an edge or a vertex, it is cut apart, so that the mesh is a manifold.

It runs on PyTorch, on CUDA, Apple GPUs, or the CPU. On Apple GPUs the stiffness matrix runs in one Metal kernel, which sums the 125 neighbors of a node in registers, tens of times faster than tensor operations, and each line of sight walks the tetrahedralization in its own Metal thread.

Meshes are textured from calibrated photographs (Waechter et al., 2014). Each view renders the mesh into a z-buffer whose depths are exact ray-plane distances through any camera model; a view is a candidate for a face only if no pixel of the face is hidden, so occluders are never copied into its texture, and it scores by the gradient magnitude integrated over the projected face. Views are chosen by alpha-expansion on a Potts energy, few seams against the best views; global seam leveling solves smooth per-vertex color offsets that make the views agree along the seams, with Huber weights against texture edges blurred differently; the patches are cut out of the images at full resolution, packed by maximal rectangles, baked, and written as OBJ with PNG pages.

Meshes are simplified by quadric error edge collapses (Garland and Heckbert, 1997): each round collapses together many of the cheapest edges whose neighborhoods do not overlap, keeping the order of the sequential algorithm, the topology, and the boundary; vertex colors add quadrics of their own (Hoppe, 1999), which keep color boundaries and give each new vertex the colors of the old faces at its position. Unsupported surface, where the reconstruction closes open borders, is trimmed by its distance to the samples relative to their local spacing; small components are dropped; vertices take the colors of the nearest samples.

| Choice | Options (default first) |
|---|---|
| `MeshingMethod` | `SCREENED_POISSON`, `DELAUNAY_GRAPH_CUT` |
| `Device` | `AUTO`, `CPU`, `CUDA`, `MPS` |
| `Precision` | `SINGLE`, `DOUBLE` |
| `KernelBackend` | `AUTO`, `TENSOR`, `METAL` |
| `MaximumFlowMethod` (GraphAnalysis) | `DINIC`, `EDMONDS_KARP` |
| `ViewSelection` | `ALPHA_EXPANSION`, `BEST_VIEW` |
| `DataTerm` | `GRADIENT_MAGNITUDE`, `PROJECTED_AREA` |
| `GradientOperator` | `SOBEL`, `SCHARR` |
| `ColorAdjustment` | `GLOBAL_LEVELING`, `NONE` |
| `RectanglePacking` | `MAX_RECTS`, `SHELF` |

## Installation

```bash
pip install git+https://github.com/ry-yoshida-dev/SurfaceReconstruction.git
```

PyTorch comes from PyPI, which on Linux is the CUDA build. This repository's own uv environment takes the CPU build on Linux for its tests.

## Usage

Mesh oriented points, trim the surface that they do not support, and color it:

```python
from surface_reconstruction import (
    ColorTransferrer,
    ComponentFilter,
    OrientedPoints,
    PoissonParameters,
    QuadricDecimator,
    SampleDistanceTrimmer,
    ScreenedPoisson,
    SurfaceExtractor,
)

samples = OrientedPoints(points=points, normals=normals, colors=colors)
function = ScreenedPoisson(PoissonParameters(max_depth=9)).reconstruct(samples)
mesh = SurfaceExtractor().extract(function)
mesh = SampleDistanceTrimmer(max_ratio=2.0).trim(mesh, samples.points)
mesh = ComponentFilter(min_area_ratio=0.01).filter(mesh)
mesh = ColorTransferrer().transfer(mesh, samples.points, colors)
mesh = QuadricDecimator().decimate(mesh, face_count=200_000)
mesh.write_ply("mesh.ply")
```

`IndicatorFunction.evaluate` gives the function at world points in its cube, and NaN outside; it is below `iso_value` inside the surface. Points can carry `weights`, such as the number of views that agree on each, which scale the surface area each one stands for.

Mesh points that carry the cameras that saw them by graph cut, or pick either method by its default settings:

```python
from surface_reconstruction import (
    DelaunayGraphCut,
    GraphCutParameters,
    MeshingMethod,
    OrientedPoints,
    PointVisibility,
)

visibility = PointVisibility.from_pairs(
    camera_centers, point_indices, view_indices, len(points)
)
samples = OrientedPoints(points, normals, colors, visibility=visibility)
mesh = DelaunayGraphCut(GraphCutParameters(sigma_factor=0.5)).reconstruct(samples)
mesh = MeshingMethod.DELAUNAY_GRAPH_CUT.build().mesh(samples)
```

Texture a mesh from photographs and their cameras, each a `SingleCameraParameter` of [CameraParameter](https://github.com/ry-yoshida-dev/CameraParameter) whose image size matches its image:

```python
from surface_reconstruction import (
    ColorAdjustment,
    MeshTexturer,
    TextureView,
    ViewSelection,
)

views = [TextureView(image=image, camera=camera) for image, camera in pairs]
texturer = MeshTexturer(
    labeler=ViewSelection.ALPHA_EXPANSION.build(),
    color_adjuster=ColorAdjustment.GLOBAL_LEVELING.build(),
)
textured = texturer.texture(mesh, views)
textured.write_obj("textured.obj")  # with textured.mtl and textured_0.png beside it
```
