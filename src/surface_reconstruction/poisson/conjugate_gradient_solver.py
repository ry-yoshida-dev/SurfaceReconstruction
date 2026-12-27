from __future__ import annotations

from dataclasses import dataclass

import torch

from .level_system import LevelSystem


@dataclass(frozen=True)
class ConjugateGradientSolver:
    """
    Solve level systems by conjugate gradients with a Jacobi preconditioner.

    Parameters
    ----------
    iterations : int
        Maximum number of iterations.
    tolerance : float
        Ratio of the residual norm to the right-hand side norm at which to stop.
    check_interval : int, default 8
        Iterations between residual checks. A check copies a scalar to the host and
        so waits for the device; between checks the iterations queue without pause.
    """

    iterations: int
    tolerance: float
    check_interval: int = 8

    def solve(self, system: LevelSystem, right_hand_side: torch.Tensor) -> torch.Tensor:
        """
        Solve the system for the values of its unknown nodes.

        Parameters
        ----------
        system : LevelSystem
            Symmetric positive definite system.
        right_hand_side : torch.Tensor
            Right-hand side at the unknown nodes, (N,).

        Returns
        -------
        torch.Tensor
            Solution at the unknown nodes, (N,).
        """
        inverse_diagonal = 1.0 / system.diagonal()
        solution = torch.zeros_like(right_hand_side)
        residual = right_hand_side.clone()
        threshold = self.tolerance**2 * float(
            torch.dot(right_hand_side, right_hand_side).item()
        )
        preconditioned = inverse_diagonal * residual
        direction = preconditioned.clone()
        alignment = torch.dot(residual, preconditioned)
        for iteration in range(self.iterations):
            if (
                iteration % self.check_interval == 0
                and float(torch.dot(residual, residual).item()) <= threshold
            ):
                break
            product = system.apply(direction)
            curvature = torch.dot(direction, product)
            # Past exact convergence the direction vanishes; stay put without a sync.
            step = torch.where(curvature > 0.0, alignment / curvature, 0.0)
            solution = solution + step * direction
            residual = residual - step * product
            preconditioned = inverse_diagonal * residual
            new_alignment = torch.dot(residual, preconditioned)
            ratio = torch.where(alignment > 0.0, new_alignment / alignment, 0.0)
            direction = preconditioned + ratio * direction
            alignment = new_alignment
        return solution
