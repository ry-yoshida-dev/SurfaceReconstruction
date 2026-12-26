# simplification

## Overview

Mesh simplification by quadric error edge collapses, many independent collapses per round.

## Components

| Component | Description |
|---|---|
| [quadric_decimator.py](quadric_decimator.py) | `QuadricDecimator`: rounds of the cheapest independent valid collapses down to a face count |
| [vertex_quadrics.py](vertex_quadrics.py) | `VertexQuadrics`: the area-weighted plane quadrics of every vertex, with boundary planes |
| [color_quadrics.py](color_quadrics.py) | `ColorQuadrics`: the color error of every vertex, reduced to a quadric in the position (Hoppe) |
| [collapse_placement.py](collapse_placement.py) | `CollapsePlacement`: the position of least quadric error, by a truncated eigen solve |
| [collapse_validity.py](collapse_validity.py) | `CollapseValidity`: the link condition, boundary and branching locks, and normal flips |
| [independent_collapses.py](independent_collapses.py) | `IndependentCollapses`: edges whose neighborhoods do not overlap, each the cheapest around it |
