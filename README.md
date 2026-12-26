# SurfaceReconstruction

## Overview

SurfaceReconstruction turns point clouds into triangle meshes, such as the dense points of [MultiViewStereo](https://github.com/ry-yoshida-dev/MultiViewStereo).

Screened Poisson reconstruction (Kazhdan and Hoppe, 2013) fits an indicator function whose gradient matches the sample normals and whose values at the samples agree. The function is a sum of quadratic B-splines over an adaptive octree: each sample sits at the finest depth whose cell holds enough samples, so sparse regions come out smoother, and the domain's faces are free boundaries, so open scenes need no closing surface. Every depth is stored as a sparse grid of 8^3 bricks; the normal equations are solved from coarse to fine with conjugate gradients, each depth correcting the coarser function, which enters exactly through the two-scale relation of the B-splines. Marching cubes then triangulates the cells that the surface crosses, found from coarse to fine and grown until no crossing is left open, so the mesh is watertight.

It runs on PyTorch, on CUDA, Apple GPUs, or the CPU. On Apple GPUs the stiffness matrix runs in one Metal kernel, which sums the 125 neighbors of a node in registers, tens of times faster than tensor operations.

| Choice | Options (default first) |
|---|---|
| `Device` | `AUTO`, `CPU`, `CUDA`, `MPS` |
| `Precision` | `SINGLE`, `DOUBLE` |
| `KernelBackend` | `AUTO`, `TENSOR`, `METAL` |

## Installation

```bash
pip install git+https://github.com/ry-yoshida-dev/SurfaceReconstruction.git
```

PyTorch comes from PyPI, which on Linux is the CUDA build. This repository's own uv environment takes the CPU build on Linux for its tests.

## Usage

Mesh oriented points:

```python
from surface_reconstruction import (
    OrientedPoints,
    PoissonParameters,
    ScreenedPoisson,
    SurfaceExtractor,
)

samples = OrientedPoints(points=points, normals=normals)
function = ScreenedPoisson(PoissonParameters(max_depth=9)).reconstruct(samples)
mesh = SurfaceExtractor().extract(function)
mesh.write_ply("mesh.ply")
```

`IndicatorFunction.evaluate` gives the function at any world points; it is below `iso_value` inside the surface. Points can carry `weights`, such as the number of views that agree on each, which scale the surface area each one stands for.
