from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from array_type import BoolArray, Float64Array, Int64Array
from graph_analysis import WeightMatrix
from graph_analysis.algorithms import MaximumFlowMethod, TerminalCutSolver
from scipy.spatial import KDTree

from ..kernel_backend import KernelBackend
from ..mesh.triangle_mesh import TriangleMesh
from ..oriented_points import OrientedPoints
from ..unit_cube import UnitCube
from .graph_cut_parameters import GraphCutParameters
from .lines_of_sight import LinesOfSight
from .ray_walker import RayWalker
from .ray_walkers import MetalRayWalker, TensorRayWalker
from .tetrahedralization import OUTWARD_FACETS, Tetrahedralization
from .vertex_cones import VertexCones
from .visibility_capacities import VisibilityCapacities
from .walk_geometry import WalkGeometry


@dataclass(frozen=True)
class DelaunayGraphCut:
    """
    Surface from the visibility of points in their Delaunay tetrahedralization.

    Following Labatut et al. (2009) as COLMAP implements it, every tetrahedron is
    labeled inside or outside by a minimum cut. Each line of sight from a camera to a
    point it saw crosses free space: the facets it crosses cost its weight to cut,
    less near the point; the camera's tetrahedron, or the outside of the convex hull,
    is linked to the outside; and the cell directly behind the point is linked to
    the inside. Beyond each convex hull facet lies an infinite cell, which lines of
    sight leave the hull into or end in; infinite cells across a hull edge cost the
    hull smoothness to separate, so that hull facets no line of sight reaches follow
    their neighbors. A surface quality term adds to every facet one minus the
    smaller cosine of the angles at which the circumspheres of its two cells meet
    it, so the cut prefers facets that lie on the surface rather than across thin
    tetrahedra. Of the minimum cuts, the one with the fewest outside cells is taken,
    and the surface is the facets between inside and outside cells, facing outside.

    Parameters
    ----------
    parameters : GraphCutParameters, default GraphCutParameters()
        Settings of the reconstruction.
    """

    parameters: GraphCutParameters = field(default_factory=GraphCutParameters)

    def _walker(self, backend: KernelBackend) -> RayWalker:
        """Return the implementation of the ray walks of a concrete backend."""
        match backend:
            case KernelBackend.METAL:
                return MetalRayWalker()
            case KernelBackend.TENSOR | KernelBackend.AUTO:
                return TensorRayWalker()

    def reconstruct(self, samples: OrientedPoints) -> TriangleMesh:
        """
        Mesh points from their visibility.

        Parameters
        ----------
        samples : OrientedPoints
            Points with their visibility, at least five and not coplanar; their
            normals are not used. Weights scale their lines of sight.

        Returns
        -------
        TriangleMesh
            Mesh of the points that the surface passes through, with their colors.

        Raises
        ------
        ValueError
            If the samples have no visibility, too few points, or no usable line of
            sight, or if the precision does not suit the device.
        scipy.spatial.QhullError
            If the points are coplanar.
        """
        visibility = samples.visibility
        if visibility is None:
            raise ValueError(
                "Invalid samples: graph-cut meshing needs their visibility."
            )
        parameters = self.parameters
        if len(samples) <= max(parameters.neighbor_count, 4):
            raise ValueError("Invalid samples: fewer points than the neighbor count.")
        device = parameters.device.resolve()
        dtype = parameters.precision.on(device)
        walker = self._walker(parameters.kernel_backend.resolve(device, dtype))
        # Everything runs in the unit cube, whatever the scene's coordinates.
        cube = UnitCube.enclosing(samples.points, 1.0)
        points = cube.to_unit(samples.points)
        if parameters.jitter > 0.0:
            points = points + np.random.default_rng(0).uniform(
                -parameters.jitter, parameters.jitter, size=points.shape
            )
        tetrahedralization = Tetrahedralization.build(points)
        geometry = WalkGeometry.of(tetrahedralization, device, dtype)
        cones = VertexCones.of(tetrahedralization, geometry)
        rays = LinesOfSight.of(
            tetrahedralization,
            cube.to_unit(visibility.camera_centers),
            visibility,
            samples.point_weights,
            self._spacings(points),
        )
        capacities, inside, inside_beyond_hull = self._visibility(
            rays, geometry, cones, walker
        )
        observation_weight = float(np.mean(rays.weights))
        quality = (
            parameters.quality_weight
            * observation_weight
            * self._quality(tetrahedralization)
        )
        count = tetrahedralization.tetrahedron_count
        neighbors = tetrahedralization.neighbors
        incoming = capacities.incoming.cpu().to(torch.float64).numpy()
        # Cells: the tetrahedra, then the infinite cell beyond every hull facet.
        hull_tetrahedra, hull_facets = tetrahedralization.hull_facets
        infinite = count + np.arange(len(hull_tetrahedra), dtype=np.int64)
        tetrahedron, facet = np.nonzero(neighbors >= 0)
        adjacent = infinite[tetrahedralization.hull_adjacency]
        smoothness = np.full(
            2 * len(adjacent), parameters.hull_smoothness * observation_weight
        )
        is_outside = self._outside_cells(
            parameters.maximum_flow_method,
            count + len(infinite),
            np.concatenate(
                [
                    neighbors[tetrahedron, facet],
                    infinite,
                    hull_tetrahedra,
                    adjacent.ravel(),
                ]
            ),
            np.concatenate(
                [tetrahedron, hull_tetrahedra, infinite, adjacent[:, ::-1].ravel()]
            ),
            np.concatenate(
                [
                    incoming[tetrahedron, facet] + quality[tetrahedron, facet],
                    incoming[hull_tetrahedra, hull_facets]
                    + quality[hull_tetrahedra, hull_facets],
                    quality[hull_tetrahedra, hull_facets],
                    smoothness,
                ]
            ),
            np.concatenate(
                [
                    capacities.cameras.cpu().to(torch.float64).numpy(),
                    capacities.beyond_hull.cpu()
                    .to(torch.float64)
                    .numpy()[hull_tetrahedra, hull_facets],
                ]
            ),
            np.concatenate([inside, inside_beyond_hull[hull_tetrahedra, hull_facets]]),
        )
        across_outside = np.zeros((count, 4), dtype=np.bool_)
        across_outside[tetrahedron, facet] = is_outside[neighbors[tetrahedron, facet]]
        across_outside[hull_tetrahedra, hull_facets] = is_outside[infinite]
        return self._surface(
            samples, tetrahedralization, is_outside[:count], across_outside
        )

    @staticmethod
    def _outside_cells(
        method: MaximumFlowMethod,
        cell_count: int,
        sources: Int64Array,
        targets: Int64Array,
        capacities: Float64Array,
        outside_capacities: Float64Array,
        inside_capacities: Float64Array,
    ) -> BoolArray:
        """Return which cells a minimum cut leaves outside, with the source."""
        graph = WeightMatrix.from_edges(cell_count, sources, targets, capacities)
        cut = TerminalCutSolver(method).solve(
            graph, outside_capacities, inside_capacities
        )
        return cut.is_source_side

    def _spacings(self, points: Float64Array) -> Float64Array:
        """Return the distance of every point to its k-th nearest other point."""
        count = self.parameters.neighbor_count
        distances, _ = KDTree(points).query(points, k=[count + 1], workers=-1)
        spacings = np.asarray(distances, dtype=np.float64).reshape(-1)
        positive = spacings[spacings > 0.0]
        floor = float(np.median(positive)) if len(positive) > 0 else 1.0
        return np.where(spacings > 0.0, spacings, floor)

    def _visibility(
        self,
        rays: LinesOfSight,
        geometry: WalkGeometry,
        cones: VertexCones,
        walker: RayWalker,
    ) -> tuple[VisibilityCapacities, Float64Array, Float64Array]:
        """
        Accumulate the capacities of all lines of sight.

        A line of sight that runs along the convex hull, leaving it on both sides of
        the point, is a silhouette of the hull: the cell behind the point is outside
        the hull as the camera is, and it gives no evidence of the inside.

        Returns
        -------
        tuple[VisibilityCapacities, Float64Array, Float64Array]
            Free-space capacities, and the capacities to the inside of every
            tetrahedron, (T,), and of the infinite cell beyond every facet, (T, 4).
        """
        parameters = self.parameters
        device, dtype = geometry.planes.device, geometry.planes.dtype

        def tensor(array: np.ndarray) -> torch.Tensor:
            return torch.tensor(array, dtype=dtype, device=device)

        vertex = torch.tensor(rays.vertices, device=device)
        weights = tensor(rays.weights)
        toward_camera = tensor(rays.directions)
        ahead_starts = cones.locate(vertex, toward_camera)
        capacities = walker.free_space(
            geometry,
            vertex,
            ahead_starts,
            toward_camera,
            weights,
            tensor(parameters.sigma_factor * rays.spacings),
        )
        lengths = np.sqrt(np.sum(rays.directions**2, axis=1))
        reach = parameters.behind_factor * rays.spacings / lengths
        ahead = tensor(rays.directions * reach[:, None])
        last, exits = walker.end_cells(
            geometry, vertex, cones.locate(vertex, -ahead), -ahead
        )
        # A line of sight along the hull leaves it on both sides of the point.
        _, ahead_exits = walker.end_cells(geometry, vertex, ahead_starts, ahead)
        count = geometry.tetrahedron_count
        is_inside = exits == -1
        is_beyond = (exits >= 0) & (ahead_exits < 0)
        inside = torch.zeros(count, dtype=dtype, device=device)
        _ = inside.index_add_(0, last[is_inside], weights[is_inside])
        beyond = torch.zeros(count * 4, dtype=dtype, device=device)
        _ = beyond.index_add_(0, (last * 4 + exits)[is_beyond], weights[is_beyond])
        return (
            capacities,
            inside.cpu().to(torch.float64).numpy(),
            beyond.view(count, 4).cpu().to(torch.float64).numpy(),
        )

    def _quality(self, tetrahedralization: Tetrahedralization) -> Float64Array:
        """
        Return the surface quality cost of every facet, (T, 4), in [0, 2].

        At a facet, the circumsphere of a tetrahedron meets the facet's plane at an
        angle whose cosine is the distance from its center to the plane, towards the
        tetrahedron, over its radius; the cost is one minus the smaller cosine of the
        two sides. The circumsphere of an infinite cell is the half-space beyond its
        hull facet, at cosine one.
        """
        spheres = tetrahedralization.circumspheres
        planes = tetrahedralization.facet_planes
        is_round = np.isfinite(spheres[:, 3])
        # Flat tetrahedra have no circumsphere: their center is taken at the origin.
        centers = np.where(is_round[:, None], spheres[:, :3], 0.0)[:, None, :]
        radii = spheres[:, None, 3]
        # The outward normals point away from the tetrahedron's own side.
        heights = planes[:, :, 3] - np.sum(planes[:, :, :3] * centers, axis=2)
        cosines = np.clip(
            np.divide(
                heights,
                radii,
                out=np.ones_like(heights),
                where=np.isfinite(radii) & (radii > 0.0),
            ),
            -1.0,
            1.0,
        )
        neighbors = tetrahedralization.neighbors
        mirrors = tetrahedralization.mirrors
        is_interior = neighbors >= 0
        across = np.where(
            is_interior,
            cosines[np.maximum(neighbors, 0), np.maximum(mirrors, 0)],
            1.0,
        )
        return 1.0 - np.minimum(cosines, across)

    def _surface(
        self,
        samples: OrientedPoints,
        tetrahedralization: Tetrahedralization,
        is_outside: np.ndarray,
        across_outside: np.ndarray,
    ) -> TriangleMesh:
        """
        Return the facets between inside and outside cells, facing outside.

        Parameters
        ----------
        samples : OrientedPoints
            The points, for positions and colors.
        tetrahedralization : Tetrahedralization
            Their tetrahedralization.
        is_outside : np.ndarray
            Whether each tetrahedron is outside, (T,).
        across_outside : np.ndarray
            Whether the cell across each facet is outside, (T, 4).

        Returns
        -------
        TriangleMesh
            The surface, with the points it passes through.
        """
        tetrahedra = tetrahedralization.tetrahedra
        # Inside tetrahedra face out; outside ones face in, which happens only
        # towards infinite cells, as interior facets are taken from the inside.
        is_hull = tetrahedralization.neighbors < 0
        is_facing_out = ~is_outside[:, None] & across_outside
        is_facing_in = is_outside[:, None] & ~across_outside & is_hull
        tetrahedron, facet = np.nonzero(is_facing_out)
        outward = tetrahedra[tetrahedron[:, None], OUTWARD_FACETS[facet]]
        tetrahedron, facet = np.nonzero(is_facing_in)
        inward = tetrahedra[tetrahedron[:, None], OUTWARD_FACETS[facet][:, ::-1]]
        mesh = TriangleMesh(
            vertices=samples.points,
            faces=np.concatenate([outward, inward]),
            vertex_colors=samples.colors,
        )
        return mesh.submesh(np.ones(mesh.face_count, dtype=np.bool_))
