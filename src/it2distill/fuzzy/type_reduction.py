"""Type-reduction / defuzzification Strategy, numerically stable (log domain).

Reducers consume LOG firing strengths (log_f_lo, log_f_up: (B,R)) and rule outputs y: (B,R,A)
and return (B,A). Normalisation over rules is a softmax, which is shift-invariant: even when every
rule fires with a vanishingly small strength (far from the training data) the weights stay a valid
distribution and the output is dominated by the most relevant rule instead of collapsing to 0.

For IT2, the Nie-Tan weight is the midpoint of the firing interval, log((f_lo+f_up)/2) =
logaddexp(log f_lo, log f_up) - log 2. In the tails the UPPER MF decays slower, so the interval
midpoint is dominated by the wider (upper) membership -- the mechanism IT2 is expected to exploit
under noise.

Exact Karnik-Mendel is provided by `exact_km_interval` (switch points found without gradient, the
endpoints then recomputed as ordinary softmax-weighted averages -> differentiable by the envelope
theorem) and the `differentiable_km` reducer. Every reducer exposes `effective_weights`, the per-rule,
per-output weights w_eff with  output = sum_r w_eff[r] * y[r]  EXACTLY, which is what makes rule-level
explanations consistent with the reducer that is actually used.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from it2distill.core.registry import Registry

REDUCER_REGISTRY: Registry["Reducer"] = Registry("reducer")


def interval_midpoint_log_weights(log_f_lo: torch.Tensor, log_f_up: torch.Tensor) -> torch.Tensor:
    return torch.logaddexp(log_f_lo, log_f_up) - math.log(2.0)


def normalized_rule_weights(log_f_lo: torch.Tensor, log_f_up: torch.Tensor) -> torch.Tensor:
    """(B, R) weights summing to 1 over rules (Nie-Tan; equals T1 weights when lo == up)."""
    return torch.softmax(interval_midpoint_log_weights(log_f_lo, log_f_up), dim=1)


def _weighted_sum(w: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return (w.unsqueeze(-1) * y).sum(dim=1)


class Reducer(nn.Module):
    def forward(self, log_f_lo: torch.Tensor, log_f_up: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def effective_weights(self, log_f_lo: torch.Tensor, log_f_up: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """(B, R, A) weights with  forward(...) == (w * y).sum(1)  and  w.sum(1) == 1  per output.
        Default: the normalised interval-midpoint weights, identical for every output."""
        return normalized_rule_weights(log_f_lo, log_f_up).unsqueeze(-1).expand_as(y)


@REDUCER_REGISTRY.register("weighted_average")
class WeightedAverage(Reducer):
    """T1 defuzzification. With T1 MFs (lo == up) it coincides with Nie-Tan by definition."""

    def __init__(self, **_) -> None:
        super().__init__()

    def forward(self, log_f_lo, log_f_up, y):
        return _weighted_sum(normalized_rule_weights(log_f_lo, log_f_up), y)


@REDUCER_REGISTRY.register("nie_tan")
class NieTan(Reducer):
    """Closed-form, differentiable: weights = midpoint of the firing interval."""

    def __init__(self, **_) -> None:
        super().__init__()

    def forward(self, log_f_lo, log_f_up, y):
        return _weighted_sum(normalized_rule_weights(log_f_lo, log_f_up), y)


@REDUCER_REGISTRY.register("bounds_mixing")
class BoundsMixing(Reducer):
    """Learnable convex mix of lower- and upper-firing weighted averages (BM-style approximation)."""

    def __init__(self, **_) -> None:
        super().__init__()
        self.q_logit = nn.Parameter(torch.zeros(1))

    def forward(self, log_f_lo, log_f_up, y):
        y_lo = _weighted_sum(torch.softmax(log_f_lo, dim=1), y)
        y_up = _weighted_sum(torch.softmax(log_f_up, dim=1), y)
        q = torch.sigmoid(self.q_logit)
        return q * y_lo + (1 - q) * y_up

    def effective_weights(self, log_f_lo, log_f_up, y):
        q = torch.sigmoid(self.q_logit)
        w = q * torch.softmax(log_f_lo, dim=1) + (1 - q) * torch.softmax(log_f_up, dim=1)
        return w.unsqueeze(-1).expand_as(y)


@torch.no_grad()
def _km_switch_masks(log_lo_s: torch.Tensor, log_up_s: torch.Tensor, y_s: torch.Tensor, max_iter: int):
    """Karnik-Mendel switch points for rows sorted ascending by y (all tensors (N, R)).

    Left endpoint  y_l = min over f in [lo, up] of sum f*y / sum f : rules with y <= y_l use the UPPER
    firing, the others the LOWER one. Right endpoint y_r = max : rules with y >= y_r use the UPPER one.
    Found by the standard KM fixed-point iteration (<= R iterations), with softmax-normalised weights.
    Returns boolean masks (use_upper_left, use_upper_right)."""
    mid = torch.logaddexp(log_lo_s, log_up_s)
    yc0 = (torch.softmax(mid, 1) * y_s).sum(1, keepdim=True)

    def run(yc, upper_if):
        prev = None
        for _ in range(max_iter):
            mask = upper_if(yc)
            if prev is not None and torch.equal(mask, prev):
                break
            w = torch.softmax(torch.where(mask, log_up_s, log_lo_s), 1)
            yc = (w * y_s).sum(1, keepdim=True)
            prev = mask
        return upper_if(yc)

    return run(yc0, lambda c: y_s <= c), run(yc0, lambda c: y_s >= c)


def exact_km_interval(log_f_lo: torch.Tensor, log_f_up: torch.Tensor, y: torch.Tensor,
                      max_iter: int | None = None):
    """Exact interval type-reduction of a TSK-IT2 system.

    log_f_lo, log_f_up: (B, R) log firing bounds;  y: (B, R, A) rule outputs.
    Returns (y_lo (B,A), y_up (B,A), w_l (B,R,A), w_r (B,R,A)) where y_lo = (w_l*y).sum(1),
    y_up = (w_r*y).sum(1) and both weight sets sum to 1 over rules. Gradients flow through the
    softmax weights and y (switch points are piecewise constant, the envelope theorem applies)."""
    B, R, A = y.shape
    y_a = y.permute(0, 2, 1).reshape(B * A, R)                                   # (N, R)
    lo = log_f_lo.unsqueeze(1).expand(B, A, R).reshape(B * A, R)
    up = log_f_up.unsqueeze(1).expand(B, A, R).reshape(B * A, R)
    y_s, idx = torch.sort(y_a, dim=1)
    lo_s, up_s = torch.gather(lo, 1, idx), torch.gather(up, 1, idx)
    use_l, use_r = _km_switch_masks(lo_s.detach(), up_s.detach(), y_s.detach(), max_iter or (R + 2))
    w_l_s = torch.softmax(torch.where(use_l, up_s, lo_s), 1)
    w_r_s = torch.softmax(torch.where(use_r, up_s, lo_s), 1)
    y_lo, y_up = (w_l_s * y_s).sum(1), (w_r_s * y_s).sum(1)
    back = lambda w_s: torch.zeros_like(w_s).scatter(1, idx, w_s).view(B, A, R).permute(0, 2, 1)  # noqa: E731
    return y_lo.view(B, A), y_up.view(B, A), back(w_l_s), back(w_r_s)


@REDUCER_REGISTRY.register("differentiable_km")
class DifferentiableKM(Reducer):
    """Exact Karnik-Mendel type-reduction + defuzzification (centre of the interval [y_l, y_r])."""

    def __init__(self, **_) -> None:
        super().__init__()

    def forward(self, log_f_lo, log_f_up, y):
        y_lo, y_up, _, _ = exact_km_interval(log_f_lo, log_f_up, y)
        return 0.5 * (y_lo + y_up)

    def effective_weights(self, log_f_lo, log_f_up, y):
        _, _, w_l, w_r = exact_km_interval(log_f_lo, log_f_up, y)
        return 0.5 * (w_l + w_r)


class KarnikMendelReference:
    """Evaluation helper: exact KM interval (y_lo, y_up) for the approximation-gap analysis (A5)."""

    def __call__(self, log_f_lo, log_f_up, y):
        y_lo, y_up, _, _ = exact_km_interval(log_f_lo, log_f_up, y)
        return y_lo, y_up
