"""How faithful is "explain a decision by its top rule(s)"?  (Rules ARE the model; the decision is a
weighted blend of all of them, so an explanation that shows only k rules is a summary.)

top_rule_agreement(k): replace the model by the weighted vote of its k most active rules (weights
renormalised). For k = n_rules this reproduces the model exactly (agreement 1.0).
"""
from __future__ import annotations

import math

import numpy as np
import torch

from it2distill.fuzzy.model import FuzzyPolicyNet
from it2distill.fuzzy.type_reduction import exact_km_interval
from it2distill.fuzzy.type_reduction import BoundsMixing, DifferentiableKM, NieTan, WeightedAverage


@torch.no_grad()
def _rule_outputs_and_weights(model: FuzzyPolicyNet, obs: np.ndarray):
    model.eval()
    o = torch.as_tensor(obs, dtype=torch.float32)
    x = model._standardize(o)
    return model.consequent(x), model.rule_weights(o), model(o)        # (B,R,A), (B,R), (B,A)


@torch.no_grad()
def top_rule_agreement(model: FuzzyPolicyNet, obs: np.ndarray, top_k: int = 1) -> float:
    y, w, full = _rule_outputs_and_weights(model, obs)
    top_k = min(top_k, w.shape[1])
    vals, idx = w.topk(top_k, dim=1)
    vals = vals / vals.sum(1, keepdim=True)
    chosen = torch.gather(y, 1, idx.unsqueeze(-1).expand(-1, -1, y.shape[-1]))
    approx = (vals.unsqueeze(-1) * chosen).sum(1)
    return float((approx.argmax(1) == full.argmax(1)).float().mean())


@torch.no_grad()
def rule_concentration(model: FuzzyPolicyNet, obs: np.ndarray, mass: float = 0.9) -> dict:
    """top-1 weight and the mean number of rules needed to cover `mass` of the total activation."""
    _, w, _ = _rule_outputs_and_weights(model, obs)
    sorted_w, _ = w.sort(dim=1, descending=True)
    need = (sorted_w.cumsum(1) < mass).sum(1).float() + 1.0
    return {"top1_weight": float(sorted_w[:, 0].mean()), f"rules_for_{int(mass * 100)}pct": float(need.mean())}


@torch.no_grad()
def coverage(model: FuzzyPolicyNet, obs: np.ndarray, threshold: float = 0.1) -> dict:
    """ABSOLUTE firing of the best rule (rule weights are relative, so they hide uncovered states).

    max_firing ~ 1: some rule describes this state well. max_firing ~ 0: the state lies outside every
    rule's region and the decision is an extrapolation from the nearest rule."""
    o = torch.as_tensor(obs, dtype=torch.float32)
    log_lo, log_up = model.log_firing_strengths(o)
    max_firing = (torch.logaddexp(log_lo, log_up) - math.log(2.0)).amax(dim=1).exp()
    return {"mean_max_firing": float(max_firing.mean()),
            f"coverage_rate_{threshold:g}": float((max_firing >= threshold).float().mean())}


@torch.no_grad()
def weighted_vote_agreement(model: FuzzyPolicyNet, obs: np.ndarray) -> float:
    """Discrete actions: every rule votes for ITS preferred action at this state, with weight = its
    normalised activation. Does the action with the largest vote mass equal the model's decision?
    (The explanation 'the decision is the weighted vote of the rules'.)"""
    y, w, full = _rule_outputs_and_weights(model, obs)
    votes = y.argmax(2)                                           # (B, R)
    mass = torch.zeros(w.shape[0], y.shape[2]).scatter_add_(1, votes, w)
    return float((mass.argmax(1) == full.argmax(1)).float().mean())


def has_additive_decomposition(model: FuzzyPolicyNet) -> bool:
    """Every shipped reducer is linear in the rule outputs, output = sum_r w_eff[r,a] * y[r,a] with the
    reducer's OWN effective weights, so the margin splits EXACTLY into per-rule contributions."""
    return isinstance(model.reducer, (NieTan, WeightedAverage, BoundsMixing, DifferentiableKM))


@torch.no_grad()
def _effective(model: FuzzyPolicyNet, obs: np.ndarray):
    """(y (B,R,A), w_eff (B,R,A), output (B,A)) -- consistent with model.reducer."""
    model.eval()
    o = torch.as_tensor(obs, dtype=torch.float32)
    return model.consequent(model._standardize(o)), model.effective_weights(o), model(o)


@torch.no_grad()
def rule_contributions(model: FuzzyPolicyNet, obs: np.ndarray):
    """(contrib (B,R), margin (B,), decision (B,), runner_up (B,)).

    contrib_r = w_eff_r[a]*y_r[a] - w_eff_r[a2]*y_r[a2] (reducer-consistent effective weights);  sum_r contrib_r == output margin (exact).
    Positive = the rule supports the decision, negative = it argues for the runner-up."""
    y, w, full = _effective(model, obs)
    top2 = full.topk(2, dim=1).indices
    a, a2 = top2[:, 0], top2[:, 1]
    idx = lambda t: t.view(-1, 1, 1).expand(-1, y.shape[1], 1)          # noqa: E731
    term = lambda t: (torch.gather(w, 2, idx(t)) * torch.gather(y, 2, idx(t))).squeeze(2)   # noqa: E731
    return term(a) - term(a2), (full.gather(1, a.view(-1, 1)) - full.gather(1, a2.view(-1, 1))).squeeze(1), a, a2


@torch.no_grad()
def top_contributor_agreement(model: FuzzyPolicyNet, obs: np.ndarray, top_k: int = 1) -> float:
    """Share of states where the SUMMED contribution of the k largest-|contribution| rules is positive.
    CAUTION: k=2 always equals k=1 (the larger magnitude fixes the sign), so use
    `top_contributor_sufficiency` for the explanation-quality metric. Kept for backward compatibility."""
    if not has_additive_decomposition(model):
        return float("nan")
    contrib, _, _, _ = rule_contributions(model, obs)
    idx = contrib.abs().topk(min(top_k, contrib.shape[1]), dim=1).indices
    return float((torch.gather(contrib, 1, idx).sum(1) > 0).float().mean())


@torch.no_grad()
def rule_contributions_continuous(model: FuzzyPolicyNet, obs: np.ndarray):
    """Continuous actions: (contrib (B,R,A), baseline (B,A), output (B,A)).

    output = baseline + sum_r contrib_r EXACTLY, with baseline = unweighted mean of the rule outputs and
    contrib_r = w_eff_r * (y_r - baseline)  (uses sum_r w_eff_r = 1 per output). Additive reducers only."""
    y, w, full = _effective(model, obs)
    baseline = y.mean(dim=1)
    return w * (y - baseline.unsqueeze(1)), baseline, full


@torch.no_grad()
def top_contributor_r2(model: FuzzyPolicyNet, obs: np.ndarray, top_k: int = 1) -> float:
    """Continuous analogue of top_contributor_agreement: R^2 of reproducing the model's action from the
    baseline plus ONLY the k rules with the largest contribution norm (k = n_rules -> exactly 1.0)."""
    if not has_additive_decomposition(model):
        return float("nan")
    contrib, baseline, full = rule_contributions_continuous(model, obs)
    idx = contrib.norm(dim=2).topk(min(top_k, contrib.shape[1]), dim=1).indices
    chosen = torch.gather(contrib, 1, idx.unsqueeze(-1).expand(-1, -1, contrib.shape[2]))
    approx = baseline + chosen.sum(1)
    var = ((full - full.mean(0)) ** 2).sum() + 1e-12
    return float(1.0 - ((full - approx) ** 2).sum() / var)


@torch.no_grad()
def top_contributor_sufficiency(model: FuzzyPolicyNet, obs: np.ndarray, top_k: int = 1) -> float:
    """Discrete actions: keep ONLY the k rules with the largest |contribution to the decision margin|,
    renormalise their effective weights, recompute every action score and ask whether the decision is
    unchanged. 1.0 for k = n_rules, and (unlike a sign test on the summed contributions) genuinely
    different for k = 1, 2, 3. NaN if the reducer has no additive decomposition."""
    if not has_additive_decomposition(model):
        return float("nan")
    y, w, full = _effective(model, obs)
    contrib, _, _, _ = rule_contributions(model, obs)
    idx = contrib.abs().topk(min(top_k, contrib.shape[1]), dim=1).indices                 # (B, k)
    keep = torch.zeros_like(contrib).scatter_(1, idx, 1.0).unsqueeze(-1)                   # (B, R, 1)
    w_k = w * keep
    w_k = w_k / w_k.sum(1, keepdim=True).clamp_min(1e-12)
    return float(((w_k * y).sum(1).argmax(1) == full.argmax(1)).float().mean())


def top_contributor_score(model: FuzzyPolicyNet, obs: np.ndarray, top_k: int, kind: str) -> float:
    """Unified explanation-faithfulness score: decision sufficiency (discrete) or R^2 (continuous)."""
    return (top_contributor_sufficiency(model, obs, top_k) if kind == "discrete"
            else top_contributor_r2(model, obs, top_k))


@torch.no_grad()
def uncertainty_contributions(model: FuzzyPolicyNet, obs: np.ndarray):
    """Which rules make the KM interval wide?  (u (B,R,A), width (B,A)) with
    u_r = (w_r - w_l)_r * (y_r - centre) and sum_r u_r == y_up - y_lo EXACTLY (since sum(w_r-w_l)=0).
    Positive u: the rule widens the interval; T1 models give width 0."""
    model.eval()
    o = torch.as_tensor(obs, dtype=torch.float32)
    x = model._standardize(o)
    log_lo, log_up = model.firing(model.fuzzify(x))
    y = model.consequent(x)
    y_lo, y_up, w_l, w_r = exact_km_interval(log_lo, log_up, y)
    centre = 0.5 * (y_lo + y_up)
    return (w_r - w_l) * (y - centre.unsqueeze(1)), y_up - y_lo
