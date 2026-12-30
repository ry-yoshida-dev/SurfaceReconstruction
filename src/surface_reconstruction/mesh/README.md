# mesh

## Overview

Triangle meshes and their connected components.

## Components

| Component | Description |
|---|---|
| [triangle_mesh.py](triangle_mesh.py) | `TriangleMesh`: vertices, faces, vertex colors, areas, normals, submeshes, and PLY output |
| [mesh_components.py](mesh_components.py) | `MeshComponents`: the connected component of every face |
| [face_adjacency.py](face_adjacency.py) | `FaceAdjacency`: the pairs of faces that share an edge |
| [face_sheets.py](face_sheets.py) | `FaceSheets`: a surface that touches itself, cut apart into a manifold |
| [mesh_edges.py](mesh_edges.py) | `MeshEdges`: the unique edges and the number of faces on each |
| [vertex_faces.py](vertex_faces.py) | `VertexFaces`: the faces around every vertex, as compressed rows |
