# surface_reconstruction

## Overview

Surface reconstruction from points: screened Poisson and Delaunay graph-cut meshing, simplification, cleaning, vertex colors, and texture mapping.

## Components

| Component | Description |
|---|---|
| [poisson/](poisson/README.md) | Screened Poisson reconstruction and iso-surface extraction |
| [delaunay/](delaunay/README.md) | Delaunay graph-cut reconstruction from visibility |
| [surface_meshers/](surface_meshers/README.md) | Implementations of `SurfaceMesher` |
| [simplification/](simplification/README.md) | Quadric error decimation |
| [cleaning/](cleaning/README.md) | Trimming of unsupported faces and removal of small components |
| [texturing/](texturing/README.md) | Texture mapping from calibrated photographs |
| [mesh/](mesh/README.md) | Triangle meshes, their edges, adjacency, and connected components |
| [meshing_method.py](meshing_method.py) | `MeshingMethod`: the meshing method, which builds its default mesher |
| [surface_mesher.py](surface_mesher.py) | `SurfaceMesher`: abstract meshing of the surface of samples |
| [oriented_points.py](oriented_points.py) | `OrientedPoints`: samples with outward normals, colors, weights, and visibility |
| [point_visibility.py](point_visibility.py) | `PointVisibility`: the cameras that observed each point |
| [color_transfer.py](color_transfer.py) | `ColorTransfer`: vertex colors from the nearest samples |
| [minimum_cut.py](minimum_cut.py) | `MinimumCut`: the minimum cut of real capacities, by the exact integer maximum flow of GraphAnalysis |
| [unit_cube.py](unit_cube.py) | `UnitCube`: the similarity between the world and the unit cube |
| [kernel_backend.py](kernel_backend.py) | `KernelBackend`: tensor operations or Metal kernels for the heavy kernels |
| [device.py](device.py) | `Device`: the PyTorch device to compute on |
| [precision.py](precision.py) | `Precision`: single or double precision tensors |
