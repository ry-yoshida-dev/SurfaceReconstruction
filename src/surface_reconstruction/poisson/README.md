# poisson

## Overview

Screened Poisson reconstruction on an adaptive octree of quadratic B-splines, and extraction of its iso-surface.

## Components

| Component | Description |
|---|---|
| [laplacian_kernels/](laplacian_kernels/README.md) | Implementations of `LaplacianKernel` |
| [screened_poisson.py](screened_poisson.py) | `ScreenedPoisson`: the indicator function of oriented points, solved depth by depth |
| [poisson_parameters.py](poisson_parameters.py) | `PoissonParameters`: depths, sample density, screening, and solver settings |
| [indicator_function.py](indicator_function.py) | `IndicatorFunction`: the solved function, its evaluation, and its iso-value |
| [surface_extractor.py](surface_extractor.py) | `SurfaceExtractor`: watertight marching cubes on the cells that the surface crosses |
| [marching_cubes_table.py](marching_cubes_table.py) | `MarchingCubesTable`: the triangles of every sign pattern of a cube, generated with a consistent face rule |
| [poisson_octree.py](poisson_octree.py) | `PoissonOctree`: sample depths and areas, and the unknown nodes of every depth |
| [brick_level.py](brick_level.py) | `BrickLevel`: the nodes of one depth in a sparse grid of 8^3 bricks |
| [bspline_integrals.py](bspline_integrals.py) | `BSplineIntegrals`: one-dimensional mass, stiffness, and gradient integrals over the domain |
| [quadratic_bspline.py](quadratic_bspline.py) | The quadratic B-spline, its derivative, and its two-scale weights |
| [level_samples.py](level_samples.py) | `LevelSamples`: points located in a level, for evaluation and splatting |
| [level_stencil.py](level_stencil.py) | `LevelStencil`: the divergence of a vector field and the diagonal of the stiffness |
| [level_transfer.py](level_transfer.py) | `LevelTransfer`: exact prolongation to a finer level and its transpose |
| [level_system.py](level_system.py) | `LevelSystem`: the normal equations of the unknown nodes of a level |
| [conjugate_gradient.py](conjugate_gradient.py) | `ConjugateGradient`: Jacobi-preconditioned conjugate gradients |
| [laplacian_kernel.py](laplacian_kernel.py) | `LaplacianKernel`: the stiffness matrix applied at the unknown nodes |
| [kernel_backend.py](kernel_backend.py) | `KernelBackend`: which `LaplacianKernel` the solver uses |
