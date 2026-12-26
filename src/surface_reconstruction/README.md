# surface_reconstruction

## Overview

Surface reconstruction from points: screened Poisson and Delaunay graph-cut meshing, cleaning, and vertex colors.

## Components

| Component | Description |
|---|---|
| [poisson/](poisson/README.md) | Screened Poisson reconstruction and iso-surface extraction |
| [delaunay/](delaunay/README.md) | Delaunay graph-cut reconstruction from visibility |
| [cleaning/](cleaning/README.md) | Trimming of unsupported faces and removal of small components |
| [mesh/](mesh/README.md) | Triangle meshes and their connected components |
| [oriented_points.py](oriented_points.py) | `OrientedPoints`: samples with outward normals, colors, weights, and visibility |
| [point_visibility.py](point_visibility.py) | `PointVisibility`: the cameras that observed each point |
| [color_transfer.py](color_transfer.py) | `ColorTransfer`: vertex colors from the nearest samples |
| [unit_cube.py](unit_cube.py) | `UnitCube`: the similarity between the world and the unit cube |
| [kernel_backend.py](kernel_backend.py) | `KernelBackend`: tensor operations or Metal kernels for the heavy kernels |
| [device.py](device.py) | `Device`: the PyTorch device to compute on |
| [precision.py](precision.py) | `Precision`: single or double precision tensors |
