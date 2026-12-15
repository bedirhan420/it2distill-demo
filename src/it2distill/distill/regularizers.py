"""Composable regularisers (Composite pattern). Each returns a scalar tensor."""
from __future__ import annotations

import math
from abc import ABC, abstractmethod

import torch

from it2distill.fuzzy.model import FuzzyPolicyNet


class Regularizer(ABC):
    def __init__(self, weight: float) -> None:
        self.weight = weight

    @abstractmethod
    def penalty(self, model: FuzzyPolicyNet, x: torch.Tensor) -> torch.Tensor: ...

    def __call__(self, model, x):
        return self.weight * self.penalty(model, x) if self.weight > 0 else x.new_zeros(())


class FOURegularizer(Regularizer):
    """Penalise FOU width: prevents trivially-wide FOUs (which would hide behind 'robustness')."""
    def penalty(self, model, x):
        return model.fou_width()


class RuleSparsityRegularizer(Regularizer):
    """Encourage few active rules per sample (entropy of normalised rule weights)  -> readability."""
    def penalty(self, model, x):
        p = model.rule_weights(x)
        return -(p * torch.log(p + 1e-9)).sum(1).mean()


class CoverageRegularizer(Regularizer):
    """Make the rules DESCRIBE the data: on every training state the best rule's ABSOLUTE firing should
    reach `target`. Hinge on log-firing -> states that are already covered cost nothing, so fidelity
    is only traded where the rules would otherwise be 'islands' (decisions extrapolated by softmax)."""

    def __init__(self, weight: float, target: float = 0.3) -> None:
        super().__init__(weight)
        self.log_target = math.log(target)

    def penalty(self, model, x):
        lo, up = model.log_firing_strengths(x)
        log_best = (torch.logaddexp(lo, up) - math.log(2.0)).amax(dim=1)
        return torch.relu(self.log_target - log_best).mean()


class OverlapRegularizer(Regularizer):
    """TODO(WP4): penalise strongly overlapping MFs of different rules on the same input dim."""
    def penalty(self, model, x):  # pragma: no cover
        raise NotImplementedError


class CompositeRegularizer:
    def __init__(self, parts: list[Regularizer]) -> None:
        self.parts = parts

    def __call__(self, model, x):
        return sum((p(model, x) for p in self.parts), x.new_zeros(()))
