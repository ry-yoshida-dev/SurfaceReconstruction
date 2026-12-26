# surface_reconstruction

## Overview

Surface reconstruction from oriented points by screened Poisson meshing.

## Components

| Component | Description |
|---|---|
| [poisson/](poisson/README.md) | Screened Poisson reconstruction and iso-surface extraction |
| [mesh/](mesh/README.md) | Triangle meshes and their connected components |
| [oriented_points.py](oriented_points.py) | `OrientedPoints`: samples with outward normals, colors, and weights |
| [unit_cube.py](unit_cube.py) | `UnitCube`: the similarity between the world and the unit cube |
| [device.py](device.py) | `Device`: the PyTorch device to compute on |
| [precision.py](precision.py) | `Precision`: single or double precision tensors |
