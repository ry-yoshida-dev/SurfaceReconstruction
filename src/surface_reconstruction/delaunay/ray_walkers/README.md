# ray_walkers

## Overview

Implementations of `RayWalker`, which walk the same segments through the same cells.

## Components

| Component | Description |
|---|---|
| [tensor.py](tensor.py) | `TensorRayWalker`: all segments in lockstep with tensor operations, on any device |
| [metal.py](metal.py) | `MetalRayWalker`: one Metal thread per segment on Apple GPUs |
| [ray_walk.metal](ray_walk.metal) | The Metal source of the walks |
