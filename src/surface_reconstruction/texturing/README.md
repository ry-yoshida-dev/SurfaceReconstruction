# texturing

## Overview

Texture mapping of meshes from calibrated photographs: visibility, view selection, seam leveling, and texture atlases.

## Components

| Component | Description |
|---|---|
| [mesh_texturer.py](mesh_texturer.py) | `MeshTexturer`: candidates, labels, color offsets, and the atlas, in order |
| [texture_view.py](texture_view.py) | `TextureView`: a photograph with its camera, its pixel rays, and projections |
| [mesh_rasterizer.py](mesh_rasterizer.py) | `MeshRasterizer`: the z-buffer of a mesh in a view, with exact ray depths and per-face occlusion |
| [view_raster.py](view_raster.py) | `ViewRaster`: the nearest face and depth at every pixel, and how much of each face is hidden |
| [candidate_finder.py](candidate_finder.py) | `CandidateFinder`: the views that see each face whole, scored by a data term |
| [data_term.py](data_term.py) | `DataTerm`: gradient magnitude integral or projected area |
| [gradient_operator.py](gradient_operator.py) | `GradientOperator`: Sobel or Scharr image gradient kernel |
| [view_candidates.py](view_candidates.py) | `ViewCandidates`: candidate views of every face with their scores |
| [view_labeler.py](view_labeler.py) | `ViewLabeler`: abstract choice of one view per face |
| [view_labelers/](view_labelers/README.md) | Implementations of `ViewLabeler` |
| [view_selection.py](view_selection.py) | `ViewSelection`: the labeling method, which builds its default labeler |
| [color_adjuster.py](color_adjuster.py) | `ColorAdjuster`: abstract color offsets of the face corners |
| [color_adjusters/](color_adjusters/README.md) | Implementations of `ColorAdjuster` |
| [color_adjustment.py](color_adjustment.py) | `ColorAdjustment`: the adjustment method, which builds its default adjuster |
| [texture_atlas_builder.py](texture_atlas_builder.py) | `TextureAtlasBuilder`: charts cut from the views, packed and baked on pages |
| [rectangle_packer.py](rectangle_packer.py) | `RectanglePacker`: abstract placement of charts on pages |
| [rectangle_packers/](rectangle_packers/README.md) | Implementations of `RectanglePacker` |
| [rectangle_packing.py](rectangle_packing.py) | `RectanglePacking`: the packing method, which builds its packer |
| [textured_mesh.py](textured_mesh.py) | `TexturedMesh`: a mesh with texture coordinates and pages, and OBJ output |
| [image_sampler.py](image_sampler.py) | `ImageSampler`: bilinear reads of an image between pixel centers |
| [png_writer.py](png_writer.py) | `PngWriter`: lossless PNG encoding with the standard library |
