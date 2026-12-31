from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, Float64Array, Int64Array


@dataclass(eq=False)
class ColorQuadrics:
    """
    Quadric error of the vertex colors around every vertex (Hoppe, 1999).

    On each face the colors vary linearly, as c(x) = G x + d with the gradients G in
    the face plane. A vertex at x with colors s then errs on a face by the face area
    times |G x + d - s|^2. Summed over the faces around a vertex this is

        h^T M h - 2 s . (X^T h) + a |s|^2,  h = (x, 1),

    with M the sum of the areas times u u^T for the rows u = (g, d) of every color,
    X the sum of the areas times the rows, and a the area. For a position the best
    colors are X^T h / a, which leaves the error h^T (M - X X^T / a) h: a quadric in
    the position alone, added to the geometric one. Collapses thus keep color
    boundaries and give the new vertex the colors that the old faces had there,
    exactly where the colors are linear. The arrays add up as vertices merge.

    Parameters
    ----------
    moments : Float64Array
        M of every vertex, (V, 4, 4).
    crosses : Float64Array
        X of every vertex, (V, 4, C).
    areas : Float64Array
        a of every vertex, (V,).
    """

    moments: Float64Array
    crosses: Float64Array
    areas: Float64Array

    @classmethod
    def from_colors(
        cls, vertices: Float64Array, faces: Int64Array, colors: Float64Array
    ) -> ColorQuadrics:
        """
        Sum the color quadrics of the faces around every vertex.

        Parameters
        ----------
        vertices : Float64Array
            Vertex positions, (V, 3).
        faces : Int64Array
            Vertex indices of every triangle, (F, 3).
        colors : Float64Array
            Colors of every vertex, (V, C).

        Returns
        -------
        ColorQuadrics
            The quadrics; degenerate faces add nothing.
        """
        corners = vertices[faces]
        first = corners[:, 1] - corners[:, 0]
        second = corners[:, 2] - corners[:, 0]
        normals = np.cross(first, second)
        squared = np.sum(normals**2, axis=1, keepdims=True)
        is_proper = squared > 0.0
        # Gradients of the barycentric coordinates of the second and third corners.
        toward_second = np.divide(
            np.cross(second, normals),
            squared,
            out=np.zeros_like(normals),
            where=is_proper,
        )
        toward_third = np.divide(
            np.cross(normals, first),
            squared,
            out=np.zeros_like(normals),
            where=is_proper,
        )
        values = colors[faces]
        rise_second = values[:, 1] - values[:, 0]
        rise_third = values[:, 2] - values[:, 0]
        gradients = (
            rise_second[:, :, None] * toward_second[:, None, :]
            + rise_third[:, :, None] * toward_third[:, None, :]
        )
        offsets = values[:, 0] - np.sum(gradients * corners[:, 0, None, :], axis=2)
        rows = np.concatenate([gradients, offsets[:, :, None]], axis=2)
        areas = 0.5 * np.sqrt(squared[:, 0])
        weighted = areas[:, None, None] * rows
        moments = np.sum(weighted[:, :, :, None] * rows[:, :, None, :], axis=1)
        crosses = np.swapaxes(weighted, 1, 2)
        channels = len(colors.T)
        contributions = np.concatenate(
            [
                moments.reshape(-1, 16),
                crosses.reshape(-1, 4 * channels),
                areas[:, None],
            ],
            axis=1,
        )
        owners = faces.reshape(-1)
        repeated = np.repeat(contributions, 3, axis=0)
        count = len(vertices)
        sums = np.stack(
            [
                np.bincount(owners, weights=repeated[:, k], minlength=count)
                for k in range(16 + 4 * channels + 1)
            ],
            axis=1,
        )
        return cls(
            moments=sums[:, :16].reshape(count, 4, 4),
            crosses=sums[:, 16:-1].reshape(count, 4, channels),
            areas=sums[:, -1],
        )

    def reduced(self, first: Int64Array, second: Int64Array) -> Float64Array:
        """
        Return the color error of merged vertex pairs as a quadric in the position.

        Parameters
        ----------
        first : Int64Array
            First vertex of every pair, (E,).
        second : Int64Array
            Second vertex of every pair, (E,).

        Returns
        -------
        Float64Array
            M - X X^T / a of the summed pairs, (E, 4, 4); zero where a is zero.
        """
        moments = self.moments[first] + self.moments[second]
        crosses = self.crosses[first] + self.crosses[second]
        areas = self.areas[first] + self.areas[second]
        products = np.sum(crosses[:, :, None, :] * crosses[:, None, :, :], axis=3)
        inverse = np.divide(1.0, areas, out=np.zeros_like(areas), where=areas > 0.0)
        return moments - inverse[:, None, None] * products

    def colors(
        self, first: Int64Array, second: Int64Array, positions: Float64Array
    ) -> tuple[Float64Array, BoolArray]:
        """
        Return the best colors of merged vertex pairs at their new positions.

        Parameters
        ----------
        first : Int64Array
            First vertex of every pair, (E,).
        second : Int64Array
            Second vertex of every pair, (E,).
        positions : Float64Array
            New position of every pair, (E, 3).

        Returns
        -------
        tuple[Float64Array, BoolArray]
            Colors X^T h / a, (E, C), and whether a is positive, (E,); colors are
            zero where it is not.
        """
        crosses = self.crosses[first] + self.crosses[second]
        areas = self.areas[first] + self.areas[second]
        homogeneous = np.concatenate(
            [positions, np.ones((len(positions), 1), dtype=np.float64)], axis=1
        )
        sums = np.sum(crosses * homogeneous[:, :, None], axis=1)
        is_covered = areas > 0.0
        colors = np.divide(
            sums,
            areas[:, None],
            out=np.zeros_like(sums),
            where=is_covered[:, None],
        )
        return colors, is_covered

    def merge(self, kept: Int64Array, removed: Int64Array) -> None:
        """
        Add the quadrics of removed vertices into the vertices they collapse into.

        Parameters
        ----------
        kept : Int64Array
            Surviving vertex of every collapse, (K,), distinct.
        removed : Int64Array
            Removed vertex of every collapse, (K,).
        """
        self.moments[kept] += self.moments[removed]
        self.crosses[kept] += self.crosses[removed]
        self.areas[kept] += self.areas[removed]
