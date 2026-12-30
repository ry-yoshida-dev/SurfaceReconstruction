# delaunay

## Overview

Delaunay graph-cut meshing: the tetrahedra of the samples are labeled inside or outside by a minimum cut of their visibility, and the surface is the facets between the two.

## Components

| Component | Description |
|---|---|
| [ray_walkers/](ray_walkers/README.md) | Implementations of `RayWalker` |
| [delaunay_graph_cut.py](delaunay_graph_cut.py) | `DelaunayGraphCut`: the reconstruction, from visibility capacities to the cut |
| [graph_cut_parameters.py](graph_cut_parameters.py) | `GraphCutParameters`: the settings of the reconstruction |
| [tetrahedralization.py](tetrahedralization.py) | `Tetrahedralization`: positively oriented Delaunay tetrahedra with neighbors, facet planes, circumspheres, and hull adjacency |
| [inside_boundary.py](inside_boundary.py) | `InsideBoundary`: the facets between inside and outside cells as a mesh, cut apart where it touches itself |
| [walk_geometry.py](walk_geometry.py) | `WalkGeometry`: the tetrahedralization tensors on the compute device |
| [vertex_cones.py](vertex_cones.py) | `VertexCones`: the tetrahedron that a direction leaves a vertex into |
| [lines_of_sight.py](lines_of_sight.py) | `LinesOfSight`: the lines of sight from the vertices to their cameras, with merged points given to their vertices |
| [ray_walker.py](ray_walker.py) | `RayWalker`: abstract walks of segments from vertices, facet by facet |
| [visibility_capacities.py](visibility_capacities.py) | `VisibilityCapacities`: the free-space capacities that the walks accumulate |
