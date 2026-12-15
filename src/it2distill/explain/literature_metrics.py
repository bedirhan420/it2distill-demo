"""Explainability metrics of the closest related work, so results are directly comparable.

Araballi, Khan & Mohan (2026), "Distilling Deep RL into Interpretable Fuzzy Rules" (AAAI-SS):
  FRAD  Fuzzy Rule Activation Density = mean_s sum_i (alpha_i / sum_j alpha_j)^2      (Herfindahl index of the
        normalised firing strengths; 1/R = all rules equal, 1 = a single rule decides)
  FSC   Fuzzy Set Coverage = mean_s mean_k max_i mu_{i,k}(s_k)           (PER-DIMENSION best membership)
  ASG   Action Space Granularity = Var_i(b_i)                            (spread of rule bias terms)

Our own `faithfulness.coverage` is stricter than FSC: it uses the JOINT firing of a rule over all
dimensions. FSC can be ~1 while the joint firing of every rule is ~0 (each coordinate is covered by
some rule, but no rule covers the combination) -> `explain_metrics.json` reports both.
"""
from __future__ import annotations

import numpy as np
import torch

from it2distill.fuzzy.model import FuzzyPolicyNet


@torch.no_grad()
def frad(model: FuzzyPolicyNet, obs: np.ndarray) -> float:
    w = model.rule_weights(torch.as_tensor(obs, dtype=torch.float32))
    return float((w ** 2).sum(1).mean())


@torch.no_grad()
def fsc(model: FuzzyPolicyNet, obs: np.ndarray) -> float:
    x = model._standardize(torch.as_tensor(obs, dtype=torch.float32))
    mu = model.fuzzify(x)
    mid = 0.5 * (mu.lower + mu.upper)                      # (B, R, D); T1: lower == upper
    return float(mid.amax(dim=1).mean())


@torch.no_grad()
def asg(model: FuzzyPolicyNet) -> float:
    """Variance of the rules' bias terms (mean over outputs when there are several)."""
    return float(model.consequent.rule_bias().var(dim=0, unbiased=False).mean())
