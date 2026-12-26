# surface_reconstruction

## Overview

Surface reconstruction from oriented points: screened Poisson meshing, cleaning, and vertex colors.

## Components

| Component | Description |
|---|---|
| [poisson/](poisson/README.md) | Screened Poisson reconstruction and iso-surface extraction |
| [cleaning/](cleaning/README.md) | Trimming of unsupported faces and removal of small components |
| [mesh/](mesh/README.md) | Triangle meshes and their connected components |
| [oriented_points.py](oriented_points.py) | `OrientedPoints`: samples with outward normals, colors, and weights |
| [color_transfer.py](color_transfer.py) | `ColorTransfer`: vertex colors from the nearest samples |
| [unit_cube.py](unit_cube.py) | `UnitCube`: the similarity between the world and the unit cube |
| [device.py](device.py) | `Device`: the PyTorch device to compute on |
| [precision.py](precision.py) | `Precision`: single or double precision tensors |
