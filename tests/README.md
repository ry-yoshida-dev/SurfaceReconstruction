# tests

## Overview

Pytest suite for the `surface_reconstruction` package, on sampled spheres, tori, squares, and rooms with known surfaces, and on rendered photographs of known patterns. Everything runs on the CPU; the Metal kernels are also checked where an Apple GPU is available.

## Components

| Component | Description |
|---|---|
| [surfaces.py](surfaces.py) | Samples of a sphere, a torus, and a square, a sphere and a room with the cameras that see them, and checks of the Euler characteristic and of closed oriented manifolds |
| [photographs.py](photographs.py) | Pinhole cameras looking at a target, and photographs of a smooth pattern on a mesh |
| [test_settings.py](test_settings.py) | Both ends of every range of the settings |
| [test_device.py](test_device.py) | Choice of the best device and the errors of missing ones |
| [test_mesh.py](test_mesh.py) | Meshes, their areas, normals, submeshes, PLY output, and components; oriented points and their visibility; the unit cube; and what each refuses |
| [test_poisson.py](test_poisson.py) | B-spline integrals at the boundary, nested octrees, exact prolongation and its transpose, both kernels against a direct sum, the marching cubes table, a watertight sphere and torus, precisions, and plain Poisson |
| [test_cleaning.py](test_cleaning.py) | Trimming by sample distance, an open square, component filtering, and color transfer |
| [test_graph_cut.py](test_graph_cut.py) | Point visibility, oriented tetrahedra and hull adjacency, the minimum cut, a closed sphere seen from outside and a room seen from inside, surfaces that touch themselves cut apart into manifolds, both ray walkers alike, and both meshing methods |
| [test_simplification.py](test_simplification.py) | Edges and incidences, quadric placement, independent collapses, a sphere kept closed and round, a plane kept with its boundary and colors, meshes far from the origin, and lone triangles and tetrahedra |
| [test_texturing.py](test_texturing.py) | Exact rasterized depths, occlusion, data terms and exact gradients, the image border, several pages, face adjacency, view selection, seam leveling, a textured sphere against its pattern, fallback colors, distorted lenses and panoramas against cast rays, packers, PNG round trips, and bilinear sampling |
