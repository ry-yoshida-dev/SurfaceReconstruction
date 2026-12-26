from __future__ import annotations

from dataclasses import dataclass

import torch

from .level_system import LevelSystem


@dataclass(frozen=True)
class ConjugateGradient:
    """
    Conjugate gradients with a Jacobi preconditioner.

    Parameters
    ----------
    iterations : int
        Maximum number of iterations.
    tolerance : float
        Ratio of the residual norm to the right-hand side norm at which to stop.
    """

    iterations: int
    tolerance: float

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
        for _ in range(self.iterations):
            if float(torch.dot(residual, residual).item()) <= threshold:
                break
            product = system.apply(direction)
            step = alignment / torch.dot(direction, product)
            solution = solution + step * direction
            residual = residual - step * product
            preconditioned = inverse_diagonal * residual
            new_alignment = torch.dot(residual, preconditioned)
            direction = preconditioned + (new_alignment / alignment) * direction
            alignment = new_alignment
        return solution
