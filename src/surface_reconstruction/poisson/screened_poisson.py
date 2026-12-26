from __future__ import annotations

from dataclasses import dataclass, field

import torch

from ..kernel_backend import KernelBackend
from ..oriented_points import OrientedPoints
from ..unit_cube import UnitCube
from .conjugate_gradient import ConjugateGradient
from .indicator_function import IndicatorFunction
from .laplacian_kernel import LaplacianKernel
from .laplacian_kernels import MetalLaplacianKernel, TensorLaplacianKernel
from .level_samples import LevelSamples
from .level_stencil import LevelStencil
from .level_system import LevelSystem
from .level_transfer import LevelTransfer
from .poisson_octree import PoissonOctree
from .poisson_parameters import PoissonParameters


@dataclass(frozen=True)
class ScreenedPoisson:
    """
    Screened Poisson surface reconstruction (Kazhdan and Hoppe, 2013).

    The indicator function minimizes the integral of the squared difference between
    its gradient and the vector field of the sample normals, plus a screening term
    that pulls its values at the samples towards a common value. It is a sum of
    quadratic B-splines over an adaptive octree, with free boundaries at the faces of
    the cube. The normal equations are solved depth by depth from coarse to fine with
    conjugate gradients, each depth correcting the function of the coarser ones: a
    cascadic multigrid in which the coarser function enters each finer depth exactly,
    through the two-scale relation of the B-splines.

    Parameters
    ----------
    parameters : PoissonParameters, default PoissonParameters()
        Settings of the reconstruction.
    """

    parameters: PoissonParameters = field(default_factory=PoissonParameters)

    def _kernel(self, backend: KernelBackend) -> LaplacianKernel:
        """Return the implementation of the stiffness matrix of a concrete backend."""
        match backend:
            case KernelBackend.METAL:
                return MetalLaplacianKernel()
            case KernelBackend.TENSOR | KernelBackend.AUTO:
                return TensorLaplacianKernel()

    def reconstruct(self, points: OrientedPoints) -> IndicatorFunction:
        """
        Reconstruct the indicator function of oriented points.

        Parameters
        ----------
        points : OrientedPoints
            Samples with outward normals, at least one.

        Returns
        -------
        IndicatorFunction
            The function and the iso-value of its surface.
        """
        parameters = self.parameters
        device = parameters.device.resolve()
        dtype = parameters.precision.on(device)
        cube = UnitCube.enclosing(points.points, parameters.scale)
        unit = cube.to_unit(points.points)
        weights = points.point_weights
        octree = PoissonOctree.build(
            unit,
            weights,
            parameters.max_depth,
            parameters.full_depth,
            parameters.samples_per_node,
            device,
            dtype,
        )
        positions = torch.as_tensor(unit, dtype=dtype, device=device)
        areas = torch.as_tensor(octree.sample_areas, dtype=dtype, device=device)
        sample_depths = torch.as_tensor(octree.sample_depths, device=device)
        # Each sample adds its area times its normal, smoothed by the B-splines of
        # its depth, which integrate to h^3.
        normal_field = torch.tensor(points.normals, dtype=dtype, device=device)
        normal_field = normal_field * areas[:, None]

        constraints: list[torch.Tensor] = []
        for level in reversed(octree.levels):
            at_depth = torch.nonzero(torch.eq(sample_depths, level.depth)).reshape(-1)
            divergence = torch.zeros(level.size, dtype=dtype, device=device)
            if len(at_depth) > 0:
                samples = LevelSamples.locate(level, positions[at_depth])
                field_values = normal_field[at_depth][samples.point_index]
                field_values = field_values * 2.0 ** (3 * level.depth)
                halos = torch.stack(
                    [level.halo(component) for component in samples.splat(field_values)]
                )
                divergence = LevelStencil(level).divergence(halos)
            if constraints:
                finer = octree.levels[level.depth + 1]
                divergence = divergence + LevelTransfer(finer).restrict(
                    constraints[-1], level.size
                )
            constraints.append(divergence)
        constraints.reverse()

        solver = ConjugateGradient(parameters.iterations, parameters.tolerance)
        kernel = self._kernel(parameters.kernel_backend.resolve(device, dtype))
        coefficients: list[torch.Tensor] = []
        coarser = torch.zeros(0, dtype=dtype, device=device)
        for level, constraint in zip(octree.levels, constraints, strict=True):
            samples = LevelSamples.locate(level, positions)
            screening = (
                parameters.screening_weight
                * 2.0**level.depth
                * areas[samples.point_index]
            )
            system = LevelSystem(level, samples, screening, kernel)
            if level.depth == 0:
                coarser = torch.zeros(level.size, dtype=dtype, device=device)
            else:
                coarser = LevelTransfer(level).prolong(coarser + coefficients[-1])
            right_hand_side = constraint[level.unknown_index] - system.energy_gradient(
                coarser
            )
            coefficients.append(level.expand(solver.solve(system, right_hand_side)))

        function = IndicatorFunction(
            cube=cube,
            levels=octree.levels,
            coefficients=tuple(coefficients),
            iso_value=0.0,
        )
        values = function.evaluate_unit(positions)
        iso_value = float((torch.sum(values * areas) / torch.sum(areas)).item())
        return IndicatorFunction(
            cube=cube,
            levels=octree.levels,
            coefficients=tuple(coefficients),
            iso_value=iso_value,
        )
