from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
import torch
from array_type import Int64Array

from .bspline_integrals import BRICK_SIZE, BSplineIntegrals

HALO = 2
"""Nodes gathered on each side of a brick: the stencil reaches two nodes away."""

HALO_SIZE = BRICK_SIZE + 2 * HALO
"""Nodes along each axis of a brick with its halo."""

PARENT_SIZE = BRICK_SIZE // 2 + 1
"""Coarser nodes along each axis whose B-splines refine into the nodes of a brick."""

_KEY_BITS = 21


def _keys(coordinates: Int64Array) -> Int64Array:
    """
    Pack nonnegative brick coordinates into sortable integers.

    Parameters
    ----------
    coordinates : Int64Array
        Brick coordinates with shape (B, 3), each below 2^21.

    Returns
    -------
    Int64Array
        Keys with shape (B,).
    """
    return (
        (coordinates[:, 0] << (2 * _KEY_BITS))
        | (coordinates[:, 1] << _KEY_BITS)
        | coordinates[:, 2]
    )


@dataclass(frozen=True, eq=False)
class BrickLevel:
    """
    Sparse grid of the B-spline nodes of one depth, stored in bricks of 8^3 nodes.

    A coefficient vector of the level holds 512 values per brick, brick after brick,
    in x, y, z order within a brick. The unknown nodes are those whose coefficients
    the solver estimates; the bricks also cover every node within two nodes of an
    unknown node, so stencils and coarser functions are exact at the unknown nodes.
    Lookups that miss the grid return the sentinel index, the vector length, which
    reads as zero after padding.

    Parameters
    ----------
    integrals : BSplineIntegrals
        Integrals of the B-splines of the depth.
    brick_coordinates : Int64Array
        Brick coordinates with shape (B, 3), sorted by key.
    keys : torch.Tensor
        Sorted keys of the bricks, int64 (B,).
    is_unknown : torch.Tensor
        Whether each node is unknown, bool (B * 512,).
    unknown_index : torch.Tensor
        Vector index of every unknown node, int64 (N,), increasing.
    unknown_halo_index : torch.Tensor
        Index in the bricks with halos of every unknown node, int64 (N,).
    unknown_mass : torch.Tensor
        Mass table row of every unknown node per axis, (3, N, 5).
    unknown_stiffness : torch.Tensor
        Stiffness table row of every unknown node per axis, (3, N, 5).
    halo_index : torch.Tensor
        Index into the padded vector of every node of every brick with its halo,
        int64 (B * 12^3,).
    mass : torch.Tensor
        Mass table rows of the nodes of each brick per axis, (3, B, 8, 5).
    stiffness : torch.Tensor
        Stiffness table rows per axis, (3, B, 8, 5).
    gradient : torch.Tensor
        Gradient table rows per axis, (3, B, 8, 5).
    parent_index : torch.Tensor or None
        Index into the padded vector of the coarser level of the 5^3 coarser nodes
        that refine into each brick, int64 (B * 125,); None at depth zero.
    """

    integrals: BSplineIntegrals
    brick_coordinates: Int64Array
    keys: torch.Tensor
    is_unknown: torch.Tensor
    unknown_index: torch.Tensor
    unknown_halo_index: torch.Tensor
    unknown_mass: torch.Tensor
    unknown_stiffness: torch.Tensor
    halo_index: torch.Tensor
    mass: torch.Tensor
    stiffness: torch.Tensor
    gradient: torch.Tensor
    parent_index: torch.Tensor | None

    @classmethod
    def build(
        cls,
        depth: int,
        unknown_nodes: Int64Array,
        parent: BrickLevel | None,
        device: torch.device,
        dtype: torch.dtype,
    ) -> BrickLevel:
        """
        Build the level of the given unknown nodes.

        Parameters
        ----------
        depth : int
            Depth of the level.
        unknown_nodes : Int64Array
            Distinct shifted node indices with shape (N, 3), each in [0, 2^d + 2).
        parent : BrickLevel or None
            Level of depth d - 1, or None at depth zero.
        device : torch.device
            Device of the tensors.
        dtype : torch.dtype
            Floating type of the tables.

        Returns
        -------
        BrickLevel
            The level.

        Raises
        ------
        ValueError
            If the parent is missing or of the wrong depth.
        """
        if (depth == 0) != (parent is None) or (
            parent is not None and parent.depth != depth - 1
        ):
            raise ValueError("Invalid parent: the level of the next coarser depth.")
        integrals = BSplineIntegrals(depth)
        nodes = np.asarray(unknown_nodes, dtype=np.int64).reshape(-1, 3)
        brick_count_per_axis = integrals.padded_count // BRICK_SIZE
        # The bricks of the 2^3 corners of each node's 5^3 neighborhood cover it.
        corners = np.array(
            [
                [x, y, z]
                for x in (-HALO, HALO)
                for y in (-HALO, HALO)
                for z in (-HALO, HALO)
            ],
            dtype=np.int64,
        )
        candidates = ((nodes[:, None, :] + corners) // BRICK_SIZE).reshape(-1, 3)
        is_inside = np.all(
            (candidates >= 0) & (candidates < brick_count_per_axis), axis=1
        )
        candidate_keys = _keys(candidates[is_inside])
        keys, first = np.unique(candidate_keys, return_index=True)
        coordinates = candidates[is_inside][first]
        brick_count = len(keys)

        def slots(query: Int64Array) -> Int64Array:
            """Return the brick slot of each brick coordinate, or -1 if absent."""
            is_valid = np.all(query >= 0, axis=-1)
            query_keys = _keys(np.where(is_valid[..., None], query, 0).reshape(-1, 3))
            position = np.minimum(np.searchsorted(keys, query_keys), brick_count - 1)
            is_found = np.equal(keys[position], query_keys) & is_valid.reshape(-1)
            return np.where(is_found, position, -1).reshape(query.shape[:-1])

        brick_volume = BRICK_SIZE**3
        sentinel = brick_count * brick_volume
        node_slots = slots(nodes // BRICK_SIZE)
        local = nodes % BRICK_SIZE
        unknown_index = (
            node_slots * brick_volume
            + (local[:, 0] * BRICK_SIZE + local[:, 1]) * BRICK_SIZE
            + local[:, 2]
        )
        order = np.argsort(unknown_index)
        unknown_index = unknown_index[order]
        node_slots = node_slots[order]
        local = local[order]
        is_unknown = np.zeros(sentinel, dtype=np.bool_)
        is_unknown[unknown_index] = True
        halo_local = local + HALO
        unknown_halo_index = (
            (node_slots * HALO_SIZE + halo_local[:, 0]) * HALO_SIZE + halo_local[:, 1]
        ) * HALO_SIZE + halo_local[:, 2]
        unknown_rows = coordinates[node_slots] * BRICK_SIZE + local

        def unknown_table(table: np.ndarray) -> torch.Tensor:
            """Gather the table rows of every unknown node along each axis."""
            gathered = np.stack([table[unknown_rows[:, axis]] for axis in range(3)])
            return torch.as_tensor(gathered, dtype=dtype, device=device).contiguous()

        offsets = np.arange(-1, 2, dtype=np.int64)
        neighbor_offsets = np.stack(
            np.meshgrid(offsets, offsets, offsets, indexing="ij"), axis=-1
        )
        neighbors = slots(coordinates[:, None, None, None, :] + neighbor_offsets)
        positions = np.arange(-HALO, BRICK_SIZE + HALO, dtype=np.int64)
        brick_offset = positions // BRICK_SIZE + 1
        within = positions % BRICK_SIZE
        neighbor = neighbors[
            :,
            brick_offset[:, None, None],
            brick_offset[None, :, None],
            brick_offset[None, None, :],
        ]
        within_flat = (
            within[:, None, None] * BRICK_SIZE + within[None, :, None]
        ) * BRICK_SIZE + within[None, None, :]
        halo_index = np.where(
            neighbor >= 0, neighbor * brick_volume + within_flat, sentinel
        )

        def rows(table: np.ndarray) -> torch.Tensor:
            """Gather the table rows of the nodes of every brick along each axis."""
            index = (
                coordinates[:, :, None] * BRICK_SIZE
                + np.arange(BRICK_SIZE, dtype=np.int64)[None, None, :]
            )
            gathered = np.moveaxis(table[index], 1, 0)
            return torch.as_tensor(gathered, dtype=dtype, device=device).contiguous()

        parent_index = None
        if parent is not None:
            parent_offsets = np.arange(PARENT_SIZE, dtype=np.int64)
            parent_nodes = (
                coordinates[:, None, None, None, :] * (BRICK_SIZE // 2)
                + np.stack(
                    np.meshgrid(
                        parent_offsets, parent_offsets, parent_offsets, indexing="ij"
                    ),
                    axis=-1,
                )
            ).reshape(-1, 3)
            parent_index = parent.lookup(
                torch.as_tensor(parent_nodes, dtype=torch.int64, device=device)
            )
        return cls(
            integrals=integrals,
            brick_coordinates=coordinates,
            keys=torch.as_tensor(keys, dtype=torch.int64, device=device),
            is_unknown=torch.as_tensor(is_unknown, device=device),
            unknown_index=torch.as_tensor(unknown_index, device=device),
            unknown_halo_index=torch.as_tensor(unknown_halo_index, device=device),
            unknown_mass=unknown_table(integrals.mass),
            unknown_stiffness=unknown_table(integrals.stiffness),
            halo_index=torch.as_tensor(halo_index.reshape(-1), device=device),
            mass=rows(integrals.mass),
            stiffness=rows(integrals.stiffness),
            gradient=rows(integrals.gradient),
            parent_index=parent_index,
        )

    @cached_property
    def compact_unknown_halo_index(self) -> torch.Tensor:
        """
        Return the halo index of every unknown node as 32-bit integers, cached.

        Returns
        -------
        torch.Tensor
            :attr:`unknown_halo_index` as int32 (N,), for GPU kernels that read it
            unsigned: exact while the halos hold fewer than 2^32 values.
        """
        return self.unknown_halo_index.to(torch.int32)

    @property
    def depth(self) -> int:
        """Return the depth d."""
        return self.integrals.depth

    @property
    def brick_count(self) -> int:
        """Return the number of bricks B."""
        return len(self.brick_coordinates)

    @property
    def size(self) -> int:
        """Return the length B * 512 of a coefficient vector, also the sentinel."""
        return self.brick_count * BRICK_SIZE**3

    @property
    def unknown_count(self) -> int:
        """Return the number of unknown nodes N."""
        return len(self.unknown_index)

    def expand(self, unknowns: torch.Tensor) -> torch.Tensor:
        """
        Write values of the unknown nodes into a coefficient vector.

        Parameters
        ----------
        unknowns : torch.Tensor
            Values of the unknown nodes, (N,).

        Returns
        -------
        torch.Tensor
            Coefficient vector (B * 512,), zero at the other nodes.
        """
        values = torch.zeros(self.size, dtype=unknowns.dtype, device=unknowns.device)
        values[self.unknown_index] = unknowns
        return values

    def lookup(self, nodes: torch.Tensor) -> torch.Tensor:
        """
        Return the vector index of each shifted node index, or the sentinel.

        Parameters
        ----------
        nodes : torch.Tensor
            Shifted node indices, int64 (M, 3); any values.

        Returns
        -------
        torch.Tensor
            Indices into a padded coefficient vector, int64 (M,).
        """
        bricks = torch.div(nodes, BRICK_SIZE, rounding_mode="floor")
        is_valid = torch.all(bricks >= 0, dim=1) & torch.all(
            bricks < 2**_KEY_BITS, dim=1
        )
        bricks = torch.where(is_valid[:, None], bricks, 0)
        keys = (
            (bricks[:, 0] << (2 * _KEY_BITS))
            | (bricks[:, 1] << _KEY_BITS)
            | bricks[:, 2]
        )
        position = torch.clamp(
            torch.searchsorted(self.keys, keys), max=self.brick_count - 1
        )
        is_found = torch.eq(self.keys[position], keys) & is_valid
        local = nodes - bricks * BRICK_SIZE
        within = (local[:, 0] * BRICK_SIZE + local[:, 1]) * BRICK_SIZE + local[:, 2]
        return torch.where(is_found, position * BRICK_SIZE**3 + within, self.size)

    def pad(self, values: torch.Tensor) -> torch.Tensor:
        """
        Append the zero that sentinel indices read.

        Parameters
        ----------
        values : torch.Tensor
            Coefficient vector (B * 512,) or stacked vectors (C, B * 512).

        Returns
        -------
        torch.Tensor
            The vector with one more trailing zero.
        """
        return torch.nn.functional.pad(values, (0, 1))

    def halo(self, values: torch.Tensor) -> torch.Tensor:
        """
        Gather every brick with its halo.

        Parameters
        ----------
        values : torch.Tensor
            Coefficient vector (B * 512,).

        Returns
        -------
        torch.Tensor
            Values with shape (B, 12, 12, 12); nodes outside the grid read zero.
        """
        return self.pad(values)[self.halo_index].view(
            self.brick_count, HALO_SIZE, HALO_SIZE, HALO_SIZE
        )
