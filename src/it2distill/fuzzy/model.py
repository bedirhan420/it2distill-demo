"""FuzzyPolicyNet: T1 and IT2 are the SAME class with different injected components (Composition)."""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from it2distill.core.interfaces import Explainable
from it2distill.core.types import Standardization

from .layers import FuzzificationLayer, RuleFiringLayer, TSKConsequentLayer
from dataclasses import dataclass

from .type_reduction import Reducer, exact_km_interval


@dataclass
class PolicyInference:
    """One-shot inference bundle. [lower, upper] is the EXACT KM interval of the action (zero width for
    T1); ood_score = -log(best rule's absolute firing) >= 0 (0 = some rule fully applies)."""
    action: torch.Tensor
    lower: torch.Tensor
    upper: torch.Tensor
    interval_width: torch.Tensor
    ood_score: torch.Tensor
    rule_outputs: torch.Tensor


class FuzzyPolicyNet(nn.Module, Explainable):
    def __init__(self, fuzzify: FuzzificationLayer, firing: RuleFiringLayer,
                 consequent: TSKConsequentLayer, reducer: Reducer,
                 standardization: Standardization) -> None:
        super().__init__()
        self.fuzzify, self.firing, self.consequent, self.reducer = fuzzify, firing, consequent, reducer
        self.register_buffer("x_mean", torch.as_tensor(standardization.mean, dtype=torch.float32))
        self.register_buffer("x_std", torch.as_tensor(standardization.std, dtype=torch.float32).clamp_min(1e-6))

    def _standardize(self, obs: torch.Tensor) -> torch.Tensor:
        return (obs - self.x_mean) / self.x_std

    # ---- inference ---------------------------------------------------
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = self._standardize(obs)
        log_lo, log_up = self.firing(self.fuzzify(x))
        return self.reducer(log_lo, log_up, self.consequent(x))

    def log_firing_strengths(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.firing(self.fuzzify(self._standardize(obs)))

    def effective_weights(self, obs: torch.Tensor) -> torch.Tensor:
        """(B, R, A): weights with  model(obs) == (w * rule_outputs).sum(1)  for THIS reducer."""
        x = self._standardize(obs)
        log_lo, log_up = self.firing(self.fuzzify(x))
        return self.reducer.effective_weights(log_lo, log_up, self.consequent(x))

    def rule_weights(self, obs: torch.Tensor) -> torch.Tensor:
        """(B, R) rule activations (sum to 1, averaged over outputs) -- rule importance / sparsity."""
        return self.effective_weights(obs).mean(-1)

    def infer(self, obs: torch.Tensor) -> PolicyInference:
        x = self._standardize(obs)
        log_lo, log_up = self.firing(self.fuzzify(x))
        y = self.consequent(x)
        lower, upper, _, _ = exact_km_interval(log_lo, log_up, y)
        best = (torch.logaddexp(log_lo, log_up) - math.log(2.0)).amax(dim=1)
        return PolicyInference(self.reducer(log_lo, log_up, y), lower, upper, upper - lower,
                               (-best).clamp_min(0.0), y)

    def prune_rules(self, keep) -> None:
        """Remove rules (keep: bool (R,)) from inference; weights of removed rules become exactly 0."""
        self.firing.prune(torch.as_tensor(keep, dtype=torch.bool))

    # ---- regularisation hooks (used by distill.regularizers) -------------
    def fou_width(self) -> torch.Tensor:
        return self.fuzzify.mf.fou_width()

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    # ---- Explainable ---------------------------------------------------
    def n_rules(self) -> int:
        return self.fuzzify.mf.n_rules

    def extract_rules(self):
        from it2distill.explain.rule_extractor import RuleExtractor
        return RuleExtractor().extract(self)
