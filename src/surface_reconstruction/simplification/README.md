# simplification

## Overview

Mesh simplification by quadric error edge collapses, many independent collapses per round.

## Components

| Component | Description |
|---|---|
| [quadric_decimator.py](quadric_decimator.py) | `QuadricDecimator`: rounds of the cheapest independent valid collapses down to a face count |
| [vertex_quadrics.py](vertex_quadrics.py) | `VertexQuadrics`: the area-weighted plane quadrics of every vertex, with boundary planes |
| [color_quadrics.py](color_quadrics.py) | `ColorQuadrics`: the color error of every vertex, reduced to a quadric in the position (Hoppe) |
| [collapse_placer.py](collapse_placer.py) | `CollapsePlacer`: the position of least quadric error, by a truncated eigen solve |
| [collapse_validator.py](collapse_validator.py) | `CollapseValidator`: the link condition, boundary and branching locks, and normal flips |
| [independent_collapse_selector.py](independent_collapse_selector.py) | `IndependentCollapseSelector`: edges whose neighborhoods do not overlap, each the cheapest around it |
