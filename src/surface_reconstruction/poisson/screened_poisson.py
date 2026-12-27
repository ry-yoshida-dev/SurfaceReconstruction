from __future__ import annotations

from dataclasses import dataclass, field

import torch

from ..kernel_backend import KernelBackend
from ..oriented_points import OrientedPoints
from ..unit_cube import UnitCube
from .brick_level import BrickLevel
from .conjugate_gradient_solver import ConjugateGradientSolver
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

    def _divergence(self, level: BrickLevel, field: torch.Tensor) -> torch.Tensor:
        """Return the constraints that a field of a level puts on its nodes."""
        halos = torch.stack([level.halo(component) for component in field])
        return LevelStencil(level).divergence(halos)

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

        # The field of the samples at each depth, in that depth's B-splines.
        fields: list[torch.Tensor | None] = []
        for level in octree.levels:
            at_depth = torch.nonzero(torch.eq(sample_depths, level.depth)).reshape(-1)
            if len(at_depth) == 0:
                fields.append(None)
                continue
            samples = LevelSamples.locate(level, positions[at_depth])
            field_values = normal_field[at_depth][samples.point_index]
            fields.append(samples.splat(field_values * 2.0 ** (3 * level.depth)))
        # A node's constraint integrates its gradient against the whole field. The
        # field of finer depths enters through the two-scale relation, restricted
        # depth by depth; that of coarser depths, prolonged to the node's depth.
        constraints: list[torch.Tensor] = []
        for level in reversed(octree.levels):
            field = fields[level.depth]
            divergence = torch.zeros(level.size, dtype=dtype, device=device)
            if field is not None:
                divergence = self._divergence(level, field)
            if constraints:
                finer = octree.levels[level.depth + 1]
                divergence = divergence + LevelTransfer(finer).restrict(
                    constraints[-1], level.size
                )
            constraints.append(divergence)
        constraints.reverse()
        coarse_field: torch.Tensor | None = None
        for level in octree.levels[1:]:
            below = fields[level.depth - 1]
            if below is not None:
                coarse_field = below if coarse_field is None else coarse_field + below
            if coarse_field is not None:
                transfer = LevelTransfer(level)
                coarse_field = torch.stack(
                    [transfer.prolong(component) for component in coarse_field]
                )
                constraints[level.depth] = constraints[level.depth] + self._divergence(
                    level, coarse_field
                )

        solver = ConjugateGradientSolver(
            parameters.iterations, parameters.tolerance, parameters.check_interval
        )
        kernel = self._kernel(parameters.kernel_backend.resolve(device, dtype))
        coefficients: list[torch.Tensor] = []
        coarser = torch.zeros(0, dtype=dtype, device=device)
        for level, constraint in zip(octree.levels, constraints, strict=True):
            # Samples that reach no unknown node add nothing to the system.
            samples = LevelSamples.locate(level, positions).touching(level.is_unknown)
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
