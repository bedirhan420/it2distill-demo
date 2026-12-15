"""T-norm Strategy, in the LOG domain: log-memberships (B, R, D) -> log firing strength (B, R).

product t-norm  ->  sum of logs (exact, no underflow);  min t-norm  ->  min of logs (log is monotone).
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import torch

from it2distill.core.registry import Registry

TNORM_REGISTRY: Registry["TNorm"] = Registry("tnorm")


class TNorm(ABC):
    @abstractmethod
    def __call__(self, log_mu: torch.Tensor) -> torch.Tensor:
        """log_mu: (B, R, D) -> log firing strength (B, R)."""


@TNORM_REGISTRY.register("product")
class ProductTNorm(TNorm):
    def __init__(self, **_) -> None: ...

    def __call__(self, log_mu):
        return log_mu.sum(dim=-1)


@TNORM_REGISTRY.register("min")
class MinTNorm(TNorm):
    def __init__(self, **_) -> None: ...

    def __call__(self, log_mu):
        return log_mu.amin(dim=-1)
