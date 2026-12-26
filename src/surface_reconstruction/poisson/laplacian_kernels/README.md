# laplacian_kernels

## Overview

Implementations of `LaplacianKernel`, which compute the same products of the stiffness matrix.

## Components

| Component | Description |
|---|---|
| [tensor.py](tensor.py) | `TensorLaplacianKernel`: gathered neighborhoods and tensor contractions on any device |
| [metal.py](metal.py) | `MetalLaplacianKernel`: one Metal kernel on Apple GPUs |
| [laplacian.metal](laplacian.metal) | The Metal source of the kernel |
