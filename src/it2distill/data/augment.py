"""Noise-augmentation Strategy for training inputs (ablation A7: clean vs noise-aware distillation)."""
from __future__ import annotations

from typing import Optional, Sequence

import torch


class GaussianAugment:
    """x + u * sigma_max * std_j * z with a PER-SAMPLE level u ~ U(0, 1).

    Uniform levels (instead of one fixed sigma) keep clean/low-noise samples in every batch, so a
    noise-aware student does not trade away clean fidelity. Applied only to `noise_dims`; `obs_std`
    is the teacher's clean-state std (same scale as the evaluation noise).
    """

    def __init__(self, sigma_max: float, obs_std, noise_dims: Optional[Sequence[int]] = None) -> None:
        std = torch.as_tensor(obs_std, dtype=torch.float32)
        mask = torch.ones_like(std)
        if noise_dims is not None:
            mask = torch.zeros_like(std)
            mask[list(noise_dims)] = 1.0
        self.sigma_max = float(sigma_max)
        self.scale = std * mask

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if self.sigma_max <= 0:
            return x
        level = torch.rand(x.shape[0], 1, device=x.device) * self.sigma_max
        return x + level * torch.randn_like(x) * self.scale.to(x.device)
