"""Neural layers composing the fuzzy inference pipeline (single responsibility each)."""
from __future__ import annotations

import torch
import torch.nn as nn

from .membership import MembershipFunction, MembershipOutput
from .tnorm import TNorm


class FuzzificationLayer(nn.Module):
    def __init__(self, mf: MembershipFunction) -> None:
        super().__init__()
        self.mf = mf

    def forward(self, x: torch.Tensor) -> MembershipOutput:
        return self.mf(x)


class RuleFiringLayer(nn.Module):
    """Applies the t-norm over antecedents; returns LOG interval firing strengths (B,R) x 2."""

    def __init__(self, tnorm: TNorm) -> None:
        super().__init__()
        self.tnorm = tnorm
        self.register_buffer("log_mask", torch.zeros(0), persistent=False)   # (R,) 0 active / -1e4 pruned

    def prune(self, keep: torch.Tensor) -> None:
        """keep: bool (R,). Pruned rules get a huge negative log firing -> weight exactly 0 after the
        softmax normalisation, i.e. the rule is removed from the model without changing shapes."""
        self.log_mask = torch.where(keep.bool(), 0.0, -1e4).to(self.log_mask.device)

    def forward(self, mu: MembershipOutput) -> tuple[torch.Tensor, torch.Tensor]:
        lo, up = self.tnorm(mu.log_lower), self.tnorm(mu.log_upper)
        if self.log_mask.numel():
            lo, up = lo + self.log_mask, up + self.log_mask
        return lo, up


class TSKConsequentLayer(nn.Module):
    """Order-0: y_r = b_r.  Order-1: y_r = W_r x + b_r.   Output (B, R, A)."""

    def __init__(self, n_rules: int, n_inputs: int, n_outputs: int, order: int = 1,
                 bound: float = 0.0) -> None:
        super().__init__()
        self.bound = float(bound)
        if order not in (0, 1):
            raise ValueError("order must be 0 or 1")
        self.order = order
        self.bias = nn.Parameter(torch.zeros(n_rules, n_outputs))
        self.weight = nn.Parameter(torch.zeros(n_rules, n_outputs, n_inputs)) if order == 1 else None

    def squash(self, out: torch.Tensor) -> torch.Tensor:
        return self.bound * torch.tanh(out / self.bound) if self.bound > 0 else out

    def rule_bias(self) -> torch.Tensor:
        """(R, A) constant part as the rule really outputs it (after the bound)."""
        return self.squash(self.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.bias.unsqueeze(0).expand(x.shape[0], -1, -1)
        if self.weight is not None:
            out = out + torch.einsum("rad,bd->bra", self.weight, x)
        return self.squash(out)
