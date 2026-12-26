# tests

## Overview

Pytest suite for the `surface_reconstruction` package, on sampled spheres, tori, squares, and rooms with known surfaces. Everything runs on the CPU; the Metal kernels are also checked where an Apple GPU is available.

## Components

| Component | Description |
|---|---|
| [surfaces.py](surfaces.py) | Samples of a sphere, a torus, and a square, a sphere and a room with the cameras that see them, and checks of the Euler characteristic and of closed oriented manifolds |
| [test_mesh.py](test_mesh.py) | Meshes, their areas, normals, submeshes, PLY output, and components; oriented points; the unit cube |
| [test_poisson.py](test_poisson.py) | B-spline integrals at the boundary, nested octrees, exact prolongation and its transpose, both kernels against a direct sum, the marching cubes table, a watertight sphere and torus, precisions, and plain Poisson |
| [test_cleaning.py](test_cleaning.py) | Trimming by sample distance, an open square, component filtering, and color transfer |
| [test_graph_cut.py](test_graph_cut.py) | Point visibility, oriented tetrahedra and hull adjacency, the minimum cut, a closed sphere seen from outside and a room seen from inside, both ray walkers alike, and both meshing methods |
| [test_simplification.py](test_simplification.py) | Edges and incidences, quadric placement, independent collapses, a sphere kept closed and round, and a plane kept with its boundary and colors |
