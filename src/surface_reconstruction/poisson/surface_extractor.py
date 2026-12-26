from __future__ import annotations

from dataclasses import dataclass

import torch

from ..mesh.triangle_mesh import TriangleMesh
from .indicator_function import IndicatorFunction
from .marching_cubes_table import MarchingCubesTable


def _corner_offsets(device: torch.device) -> torch.Tensor:
    """Return the offsets of the eight corners x + 2y + 4z of a cell, (8, 3)."""
    index = torch.arange(8, device=device)
    return torch.stack([index & 1, (index >> 1) & 1, (index >> 2) & 1], dim=1)


def _edge_neighbors(device: torch.device) -> torch.Tensor:
    """Return the offsets back from an edge's start to its four cells, (3, 4, 3)."""
    bits = torch.arange(4, device=device)
    low, high, zero = bits & 1, bits >> 1, torch.zeros_like(bits)
    return torch.stack(
        [
            torch.stack([zero, low, high], dim=1),
            torch.stack([low, zero, high], dim=1),
            torch.stack([low, high, zero], dim=1),
        ]
    )


def _unique(keys: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Return the distinct values of a tensor, sorted, and where each value went.

    Parameters
    ----------
    keys : torch.Tensor
        Integers of any shape.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        The distinct values, (U,), and the index among them of every value, of the
        shape of the keys.
    """
    flat = keys.reshape(-1)
    ordered, order = torch.sort(flat)
    is_first = torch.ones_like(ordered, dtype=torch.bool)
    is_first[1:] = torch.ne(ordered[1:], ordered[:-1])
    inverse = torch.empty_like(flat)
    inverse[order] = torch.cumsum(is_first.to(torch.int64), dim=0) - 1
    return ordered[is_first], inverse.reshape(keys.shape)


def _keys(points: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack nonnegative integer coordinates below 2^bits into integers."""
    return (points[..., 0] << (2 * bits)) | (points[..., 1] << bits) | points[..., 2]


def _unpack(keys: torch.Tensor, bits: int) -> torch.Tensor:
    """Unpack integers into the coordinates that :func:`_keys` packed."""
    mask = (1 << bits) - 1
    return torch.stack([keys >> (2 * bits), (keys >> bits) & mask, keys & mask], dim=-1)


@dataclass(frozen=True)
class SurfaceExtractor:
    """
    Marching cubes on the cells of one depth that the iso-surface crosses.

    Cells are found from coarse to fine: a cell is split into its eight children when
    the function changes sign at its corners, or when finer B-splines reach into it
    and may add detail that its corners miss. At the extraction depth every cell
    around a crossed edge is added until none is missing, so a crossing that the
    coarse search found is followed to its end. The crossed cells are triangulated
    with one table and share the vertices of shared edges: the mesh is watertight
    wherever the surface stays inside the cube. Each vertex is where the function,
    interpolated linearly along its edge, equals the iso-value.

    Parameters
    ----------
    depth : int or None, default None
        Depth of the cells to triangulate; None uses the finest depth of the
        function.
    start_depth : int, default 3
        Depth whose cells all start the search.

    Raises
    ------
    ValueError
        If the depths are out of order.
    """

    depth: int | None = None
    start_depth: int = 3

    def __post_init__(self) -> None:
        """Validate the depths."""
        if self.start_depth < 0 or (
            self.depth is not None and self.depth < self.start_depth
        ):
            raise ValueError("Invalid depths: 0 <= start_depth <= depth.")

    def extract(self, function: IndicatorFunction) -> TriangleMesh:
        """
        Extract the iso-surface of a function as a triangle mesh.

        Parameters
        ----------
        function : IndicatorFunction
            Function and iso-value.

        Returns
        -------
        TriangleMesh
            World-space mesh with outward faces; empty if the surface is not found.
        """
        device = function.device
        corners = _corner_offsets(device)
        last = function.max_depth if self.depth is None else self.depth
        start = min(self.start_depth, last)
        axis = torch.arange(1 << start, device=device)
        cells = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), dim=-1)
        cells = cells.reshape(-1, 3)
        for depth in range(start, last):
            bits = depth + 1
            unique, inverse = _unique(_keys(cells[:, None, :] + corners, bits))
            values = self._values(function, _unpack(unique, bits), depth)
            is_inside = (values < 0.0)[inverse]
            is_crossed = torch.any(is_inside, dim=1) & ~torch.all(is_inside, dim=1)
            is_split = is_crossed | self._is_refined(function, cells, depth)
            cells = (2 * cells[is_split][:, None, :] + corners).reshape(-1, 3)
        return self._close(function, cells, last)

    def _values(
        self, function: IndicatorFunction, corners: torch.Tensor, depth: int
    ) -> torch.Tensor:
        """Return the function minus the iso-value at grid corners of a depth."""
        unit = corners.to(function.dtype) / float(1 << depth)
        return function.evaluate_unit(unit) - function.iso_value

    def _is_refined(
        self, function: IndicatorFunction, cells: torch.Tensor, depth: int
    ) -> torch.Tensor:
        """Return whether finer B-splines are unknown around each cell's children."""
        if depth + 1 > function.max_depth:
            return torch.zeros(len(cells), dtype=torch.bool, device=cells.device)
        level = function.levels[depth + 1]
        children = 2 * cells[:, None, :] + _corner_offsets(cells.device)
        # The center node of child cell c has the shifted index c + 1.
        index = level.lookup((children + 1).reshape(-1, 3))
        is_unknown = torch.nn.functional.pad(level.is_unknown, (0, 1))[index]
        return torch.any(is_unknown.reshape(-1, 8), dim=1)

    def _close(
        self, function: IndicatorFunction, cells: torch.Tensor, depth: int
    ) -> TriangleMesh:
        """
        Grow the cells of the extraction depth until the surface is closed, and mesh.

        Parameters
        ----------
        function : IndicatorFunction
            Function and iso-value.
        cells : torch.Tensor
            Candidate cells of the depth, int64 (C, 3).
        depth : int
            Extraction depth.

        Returns
        -------
        TriangleMesh
            The mesh.
        """
        device = cells.device
        corners = _corner_offsets(device)
        neighbors = _edge_neighbors(device)
        table = MarchingCubesTable.build()
        edge_corners = torch.tensor(table.edge_corners, device=device)
        edge_axes = torch.argmax(
            corners[edge_corners[:, 1]] - corners[edge_corners[:, 0]], dim=1
        )
        bits = depth + 1
        resolution = 1 << depth
        cell_keys, _ = _unique(_keys(cells, bits))
        corner_keys = torch.zeros(0, dtype=torch.int64, device=device)
        corner_values = torch.zeros(0, dtype=function.dtype, device=device)
        new_keys = cell_keys
        while len(new_keys) > 0:
            new_cells = _unpack(new_keys, bits)
            cell_corners = _keys(new_cells[:, None, :] + corners, bits)
            fresh, _ = _unique(cell_corners)
            fresh = fresh[~torch.isin(fresh, corner_keys)]
            values = self._values(function, _unpack(fresh, bits), depth)
            corner_keys, order = torch.sort(torch.cat([corner_keys, fresh]))
            corner_values = torch.cat([corner_values, values])[order]
            is_inside = (
                corner_values[torch.searchsorted(corner_keys, cell_corners)] < 0.0
            )
            is_crossed = torch.ne(
                is_inside[:, edge_corners[:, 0]], is_inside[:, edge_corners[:, 1]]
            )
            cell_index, edge = torch.nonzero(is_crossed, as_tuple=True)
            starts = new_cells[cell_index] + corners[edge_corners[edge, 0]]
            around = (starts[:, None, :] - neighbors[edge_axes[edge]]).reshape(-1, 3)
            is_valid = torch.all((around >= 0) & (around < resolution), dim=1)
            candidates, _ = _unique(_keys(around[is_valid], bits))
            new_keys = candidates[~torch.isin(candidates, cell_keys)]
            cell_keys = torch.sort(torch.cat([cell_keys, new_keys])).values
        cells = _unpack(cell_keys, bits)
        corner_index = torch.searchsorted(
            corner_keys, _keys(cells[:, None, :] + corners, bits)
        )
        is_inside = corner_values[corner_index] < 0.0
        is_crossed = torch.any(is_inside, dim=1) & ~torch.all(is_inside, dim=1)
        return self._triangulate(
            function,
            is_inside[is_crossed],
            _unpack(corner_keys, bits),
            corner_values,
            corner_index[is_crossed],
            depth,
        )

    def _triangulate(
        self,
        function: IndicatorFunction,
        is_inside: torch.Tensor,
        corners: torch.Tensor,
        values: torch.Tensor,
        corner_index: torch.Tensor,
        depth: int,
    ) -> TriangleMesh:
        """
        Triangulate the crossed cells.

        Parameters
        ----------
        function : IndicatorFunction
            Function, for its cube.
        is_inside : torch.Tensor
            Whether each corner of each crossed cell is inside, bool (C, 8).
        corners : torch.Tensor
            Distinct grid corners, int64 (Q, 3).
        values : torch.Tensor
            Function minus iso-value at the corners, (Q,).
        corner_index : torch.Tensor
            Index among the corners of each corner of each cell, int64 (C, 8).
        depth : int
            Depth of the cells.

        Returns
        -------
        TriangleMesh
            The mesh.
        """
        device = corners.device
        table = MarchingCubesTable.build()
        offsets = torch.tensor(table.triangle_offsets, device=device)
        triangle_edges = torch.tensor(table.triangle_edges, device=device)
        edge_corners = torch.tensor(table.edge_corners, device=device)
        patterns = torch.sum(
            is_inside.to(torch.int64) << torch.arange(8, device=device), dim=1
        )
        starts = offsets[patterns]
        counts = offsets[patterns + 1] - starts
        cell_of_triangle = torch.repeat_interleave(
            torch.arange(len(patterns), device=device), counts
        )
        first_triangle = torch.cumsum(counts, dim=0) - counts
        within = (
            torch.arange(len(cell_of_triangle), device=device)
            - first_triangle[cell_of_triangle]
        )
        edges = triangle_edges[starts[cell_of_triangle] + within].reshape(-1)
        cell_of_vertex = cell_of_triangle.repeat_interleave(3)
        first = corner_index[cell_of_vertex, edge_corners[edges, 0]]
        second = corner_index[cell_of_vertex, edge_corners[edges, 1]]
        # An edge is identified by its two corners, whichever cell it belongs to.
        unique, vertex_of = _unique(first * len(corners) + second)
        first = torch.div(unique, len(corners), rounding_mode="floor")
        second = unique - first * len(corners)
        a = values[first].cpu().to(torch.float64)
        b = values[second].cpu().to(torch.float64)
        t = (a / (a - b))[:, None]
        start = corners[first].cpu().to(torch.float64)
        end = corners[second].cpu().to(torch.float64)
        unit = (start + t * (end - start)) / float(1 << depth)
        return TriangleMesh(
            vertices=function.cube.to_world(unit.numpy()),
            faces=vertex_of.reshape(-1, 3).cpu().numpy(),
        )
