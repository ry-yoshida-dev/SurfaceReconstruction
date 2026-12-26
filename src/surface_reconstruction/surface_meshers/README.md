# surface_meshers

## Overview

Implementations of `SurfaceMesher`, one per `MeshingMethod`.

## Components

| Component | Description |
|---|---|
| [poisson.py](poisson.py) | `PoissonMesher`: the screened Poisson iso-surface, optionally trimmed, colored from the samples |
| [graph_cut.py](graph_cut.py) | `GraphCutMesher`: the Delaunay graph-cut surface, with the samples' colors |
