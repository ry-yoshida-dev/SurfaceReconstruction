from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from array_type import Float64Array

from ..unit_cube import UnitCube
from .brick_level import BrickLevel
from .level_samples import LevelSamples

_CHUNK = 2**20


@dataclass(frozen=True, eq=False)
class IndicatorFunction:
    """
    Implicit function of a screened Poisson reconstruction, and its surface value.

    The function is the sum over the depths of the B-splines of each level's nodes
    times their coefficients. It is small inside the surface and large outside, with
    a jump of about one across it; the surface is where it equals the iso-value.

    Parameters
    ----------
    cube : UnitCube
        Cube that maps the world onto the unit cube of the B-splines.
    levels : tuple[BrickLevel, ...]
        Level of every depth from zero to the finest.
    coefficients : tuple[torch.Tensor, ...]
        Coefficient vector of every level.
    iso_value : float
        Value of the function on the surface: its weighted mean over the samples.
    """

    cube: UnitCube
    levels: tuple[BrickLevel, ...]
    coefficients: tuple[torch.Tensor, ...]
    iso_value: float
    _padded: dict[int, torch.Tensor] = field(
        default_factory=dict, init=False, repr=False
    )

    @property
    def max_depth(self) -> int:
        """Return the finest depth."""
        return len(self.levels) - 1

    @property
    def device(self) -> torch.device:
        """Return the device of the coefficients."""
        return self.coefficients[0].device

    @property
    def dtype(self) -> torch.dtype:
        """Return the floating type of the coefficients."""
        return self.coefficients[0].dtype

    def _padded_coefficients(self, depth: int) -> torch.Tensor:
        """Return the coefficients of a level with their trailing zero, cached."""
        if depth not in self._padded:
            self._padded[depth] = self.levels[depth].pad(self.coefficients[depth])
        return self._padded[depth]

    def evaluate_unit(
        self, points: torch.Tensor, max_depth: int | None = None
    ) -> torch.Tensor:
        """
        Evaluate the function at points of the unit cube.

        Parameters
        ----------
        points : torch.Tensor
            Positions in the unit cube, (M, 3), on the function's device and type.
        max_depth : int or None, default None
            Finest depth to sum; None sums every depth.

        Returns
        -------
        torch.Tensor
            Values with shape (M,).
        """
        last = self.max_depth if max_depth is None else max_depth
        values = torch.zeros(len(points), dtype=self.dtype, device=self.device)
        for depth in range(last + 1):
            samples = LevelSamples.locate(self.levels[depth], points)
            _ = values.index_add_(
                0,
                samples.point_index,
                samples.evaluate_padded(self._padded_coefficients(depth)),
            )
        return values

    def evaluate(self, points: Float64Array) -> Float64Array:
        """
        Evaluate the function at world points.

        Parameters
        ----------
        points : Float64Array
            World positions with shape (M, 3).

        Returns
        -------
        Float64Array
            Values with shape (M,); NaN outside the cube, where the function is not
            defined.
        """
        unit = self.cube.to_unit(points).reshape(-1, 3)
        values = np.empty(len(unit), dtype=np.float64)
        for start in range(0, len(unit), _CHUNK):
            chunk = torch.as_tensor(
                unit[start : start + _CHUNK], dtype=self.dtype, device=self.device
            )
            values[start : start + len(chunk)] = (
                self.evaluate_unit(chunk).cpu().to(torch.float64).numpy()
            )
        is_inside = np.all((unit >= 0.0) & (unit <= 1.0), axis=1)
        return np.where(is_inside, values, np.nan)
