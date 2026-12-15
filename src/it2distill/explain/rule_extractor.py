"""Turns a trained FuzzyPolicyNet into readable IF-THEN rules.

Reading a rule: each rule owns one Gaussian per input (rule-wise MFs).
* WHICH conditions appear is decided by ABLATION, not by width: a condition is kept only if replacing
  that membership by 1 ("don't care") flips at least `min_effect` (default 5%) of the model's decisions on
  training states. Width alone is misleading: two wide, overlapping rules can still be separated by a small
  difference in one input, and a narrow but redundant condition changes nothing.
* HOW a kept condition is worded: the region where its membership is >= 0.5 (centre +- 1.177 sigma) as
  one linguistic term or a range ("near zero to positive"); if that region spans `dont_care_bins`
  or more bins the wording is "is mostly <centre term>" (graded, not crisp).
The consequent is the action the rule prefers AT ITS OWN CENTRE (order-1 consequents are linear in x,
so the preferred action can differ elsewhere). The model's decision is a weighted blend of ALL rules;
see explain.faithfulness for how much of it the top rules explain.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np
import torch

from it2distill.fuzzy.model import FuzzyPolicyNet

from .linguistic import LinguisticLabeler
from .names import ExplainNames

_MAX_SUPPORT_SAMPLES = 20_000
_HALF_WIDTH = 1.1774            # Gaussian is >= 0.5 within centre +- 1.1774 sigma


@dataclass
class ExtractedRule:
    index: int
    antecedent: List[str]
    consequent: str
    action: Optional[int] = None
    confidence: float = float("nan")
    support: float = 0.0          # mean normalised rule weight on train data (importance)
    dominant_rate: float = 0.0    # fraction of train samples where this rule has the largest weight
    conditions: List[int] = field(default_factory=list)   # input dim of each antecedent entry (aligned)

    @property
    def n_conditions(self) -> int:
        return len(self.antecedent)

    def __str__(self) -> str:
        cond = " AND ".join(self.antecedent) if self.antecedent else "TRUE (always applicable)"
        return f"IF {cond} THEN {self.consequent}"


class RuleExtractor:
    def __init__(self, dont_care_bins: int = 4, min_effect: float = 0.05) -> None:
        """dont_care_bins: >=0.5 regions spanning this many bins are worded 'mostly <term>'.
        min_effect: minimum fraction of decisions a condition must influence to be shown."""
        self.dont_care_bins = dont_care_bins
        self.min_effect = min_effect

    @torch.no_grad()
    def relevance(self, model: FuzzyPolicyNet, x_sample: np.ndarray, discrete: bool = True) -> np.ndarray:
        """(R, D) effect of removing each condition: fraction of decisions that flip (discrete actions)
        or relative squared output change (continuous), on `x_sample`."""
        model.eval()
        o = torch.as_tensor(x_sample, dtype=torch.float32)
        x = model._standardize(o)
        mu = model.fuzzify(x)
        y = model.consequent(x)
        base = model.reducer(*model.firing(mu), y)
        n_rules, n_dims = mu.log_lower.shape[1], mu.log_lower.shape[2]
        effect = np.zeros((n_rules, n_dims))
        scale = base.var(0).sum() + 1e-9
        for r in range(n_rules):
            for j in range(n_dims):
                ll, lu = mu.log_lower.clone(), mu.log_upper.clone()
                ll[:, r, j], lu[:, r, j] = 0.0, 0.0                   # membership := 1
                pred = model.reducer(model.firing.tnorm(ll), model.firing.tnorm(lu), y)
                if discrete:
                    effect[r, j] = float((pred.argmax(1) != base.argmax(1)).float().mean())
                else:
                    effect[r, j] = float(((pred - base) ** 2).sum(1).mean() / scale)
        return effect

    @staticmethod
    def _rule_logits(model: FuzzyPolicyNet, centers_std: torch.Tensor) -> torch.Tensor:
        """TSK output of every rule evaluated at its own centre -> (R, A)."""
        c = model.consequent
        out = c.bias.clone()
        if c.weight is not None:
            out = out + torch.einsum("rad,rd->ra", c.weight, centers_std)
        return c.squash(out)

    def _condition(self, labeler: LinguisticLabeler, names: ExplainNames, dim: int,
                   lo: float, hi: float, center: float, relevant: bool = True) -> Optional[str]:
        if not relevant:
            return None
        i0, i1 = labeler.bin_index(dim, lo), labeler.bin_index(dim, hi)
        span = i1 - i0 + 1
        if span >= min(self.dont_care_bins, labeler.n_bins(dim)):
            return f"{names.features[dim]} is mostly {labeler.label(dim, center)}"
        t0, t1 = labeler.term(dim, i0), labeler.term(dim, i1)
        return f"{names.features[dim]} is {t0}" if span == 1 else f"{names.features[dim]} is {t0} to {t1}"

    @torch.no_grad()
    def extract(self, model: FuzzyPolicyNet, labeler: LinguisticLabeler, x_train: np.ndarray,
                names: ExplainNames) -> List[ExtractedRule]:
        model.eval()
        centers_std, sigma_std = model.fuzzify.mf.center_and_width()
        scale = model.x_std.cpu().numpy()
        c_raw = (centers_std * model.x_std + model.x_mean).cpu().numpy()
        half = _HALF_WIDTH * sigma_std.cpu().numpy() * scale                       # (R, D) raw units
        mf = model.fuzzify.mf
        if hasattr(mf, "binary_dims") and mf.binary_dims:             # sigmoid gate: 'flag ON' / 'flag OFF'
            on = mf.gate_direction().cpu().numpy()
            for k, d in enumerate(mf.binary_dims):
                c_raw[:, d] = np.where(on[:, k], 1.0, 0.0)
                half[:, d] = 0.1
        logits = self._rule_logits(model, centers_std)
        effect = self.relevance(model, x_train[:_MAX_SUPPORT_SAMPLES // 4], names.action_names is not None)

        w = model.rule_weights(torch.as_tensor(x_train[:_MAX_SUPPORT_SAMPLES], dtype=torch.float32)).cpu().numpy()
        support = w.mean(0)
        dominant = np.bincount(w.argmax(1), minlength=w.shape[1]) / len(w)

        rules = []
        for r in range(c_raw.shape[0]):
            antecedent, dims = [], []
            for j in range(c_raw.shape[1]):
                text = self._condition(labeler, names, j, c_raw[r, j] - half[r, j], c_raw[r, j] + half[r, j],
                                       c_raw[r, j], bool(effect[r, j] >= self.min_effect))
                if text is not None:
                    antecedent.append(text)
                    dims.append(j)
            if names.action_names is not None:
                p = torch.softmax(logits[r], dim=0)
                a = int(p.argmax())
                lin = " [linear consequent: depends on the inputs]" if model.consequent.order == 1 else ""
                cons, conf = f"{names.action_names[a]} (p={p[a]:.2f}){lin}", float(p[a])
            else:
                a, conf = None, float("nan")
                lin = " [linear consequent: depends on the inputs]" if model.consequent.order == 1 else ""
                cons = names.describe_action(logits[r].cpu().numpy()) + lin
            rules.append(ExtractedRule(r, antecedent, cons, a, conf, float(support[r]), float(dominant[r]), dims))
        return sorted(rules, key=lambda x: -x.support)

    @staticmethod
    def complexity(rules: Sequence[ExtractedRule]) -> dict:
        """Readability proxies: #rules, mean antecedent length, total conditions."""
        total = int(sum(r.n_conditions for r in rules))
        return {"n_rules": len(rules), "avg_antecedent_len": total / max(len(rules), 1),
                "total_conditions": total}
