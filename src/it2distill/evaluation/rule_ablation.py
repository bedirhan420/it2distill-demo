"""Rollout-level explanation quality: does the policy still work with only its top-k rules?

At every step the rules are ranked by their effective weight w_r (the share each rule has in the
decision). Two policies are built from the SAME student, no retraining:
  * keep-top-k   (sufficiency):        only the k heaviest rules vote  -> the explanation alone suffices
  * drop-top-k   (comprehensiveness):  the k heaviest rules are removed -> the explanation was needed
The remaining weights are renormalised to sum to 1. High return for keep-top-k with small k means
'a few rules really drive the behaviour'; a large drop for drop-top-k means the same from the other side.
"""
from __future__ import annotations

import numpy as np
import torch

from it2distill.core.types import ActionSpec
from it2distill.fuzzy.model import FuzzyPolicyNet


class TopKRulePolicy:
    def __init__(self, model: FuzzyPolicyNet, action: ActionSpec, k: int, mode: str = "keep") -> None:
        if mode not in ("keep", "drop"):
            raise ValueError("mode must be 'keep' or 'drop'")
        self.model, self.action, self.k, self.mode = model.eval(), action, int(k), mode

    @torch.no_grad()
    def output(self, obs: torch.Tensor) -> torch.Tensor:
        m = self.model
        w = m.effective_weights(obs)                                   # (B, R, A)
        y = m.consequent(m._standardize(obs))                          # (B, R, A)
        top = w.mean(-1).topk(min(self.k, w.shape[1]), dim=1).indices  # (B, k)
        mask = torch.zeros(w.shape[:2], dtype=w.dtype).scatter_(1, top, 1.0)
        if self.mode == "drop":
            mask = 1.0 - mask
        wk = w * mask.unsqueeze(-1)
        wk = wk / wk.sum(1, keepdim=True).clamp_min(1e-12)
        return (wk * y).sum(1)

    @torch.no_grad()
    def act_batch(self, obs: np.ndarray) -> np.ndarray:
        out = self.output(torch.as_tensor(obs, dtype=torch.float32))
        if self.action.kind == "discrete":
            return out.argmax(-1).numpy()
        arr = out.numpy()
        if self.action.low is not None:
            arr = np.clip(arr, np.asarray(self.action.low), np.asarray(self.action.high))
        return arr

    def act(self, obs: np.ndarray):
        a = self.act_batch(obs[None])[0]
        return int(a) if self.action.kind == "discrete" else a
