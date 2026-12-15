"""Local explanation: WHY did the model choose this action for THIS state?

Exact, additive account (Nie-Tan / weighted-average reducers), for BOTH action types:
* discrete   : the decision margin (output of the chosen action minus the runner-up) equals the SUM of
               per-rule contributions w_r * (y_r[chosen] - y_r[runner-up]);
* continuous : the action equals  baseline + sum_r contribution_r  with baseline = mean rule output and
               contribution_r = w_r * (y_r - baseline), per action component.
Rules are listed by |contribution|. Every condition is shown with its degree of satisfaction mu in
[0, 1] at this state, so a rule that is only partly applicable is visibly partly applicable."""
from __future__ import annotations

import math
from typing import Dict, Sequence

import numpy as np
import torch

from it2distill.fuzzy.model import FuzzyPolicyNet

from .faithfulness import has_additive_decomposition, rule_contributions, rule_contributions_continuous
from .names import ExplainNames
from .rule_extractor import ExtractedRule


@torch.no_grad()
def explain_instance(model: FuzzyPolicyNet, obs: np.ndarray, rules: Sequence[ExtractedRule],
                     names: ExplainNames, top_k: int = 3) -> Dict:
    model.eval()
    o = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
    x = model._standardize(o)
    w = model.rule_weights(o)[0]
    y = model.consequent(x)[0]                                   # (R, A) outputs at THIS state
    out = model(o)[0]
    log_lo, log_up = model.log_firing_strengths(o)
    max_firing = float((torch.logaddexp(log_lo, log_up) - math.log(2.0)).amax().exp())
    mu = model.fuzzify(x)
    degree = (0.5 * (mu.lower + mu.upper))[0].numpy()            # (R, D) interval midpoint
    by_index = {r.index: r for r in rules}
    discrete = names.action_names is not None
    additive = has_additive_decomposition(model)

    def act_name(a: int) -> str:
        return names.action_names[a]

    def fmt_vec(v: torch.Tensor) -> str:
        return ", ".join(f"{names.output_label(i)} {float(c):+.2f}" for i, c in enumerate(v))

    contrib = None
    if discrete and additive:
        contrib, margin, a, a2 = (t[0] for t in rule_contributions(model, obs[None]))
        order = torch.argsort(contrib.abs(), descending=True)[:top_k].tolist()
        decision = f"{act_name(int(a))} (margin {float(margin):+.2f} over {act_name(int(a2))})"
        header = "Rules that decided it (contribution to the margin; + supports the decision, - argues against):"
    elif (not discrete) and additive:
        contrib, baseline, _ = (t[0] for t in rule_contributions_continuous(model, obs[None]))      # (R, A)
        order = torch.argsort(contrib.norm(dim=1), descending=True)[:top_k].tolist()
        decision = names.describe_action(out.numpy())
        header = ("Rules that decided it (contribution to each output, relative to the average rule "
                  f"[baseline: {names.describe_action(baseline.numpy())}]):")
    else:
        order = torch.topk(w, min(top_k, len(w))).indices.tolist()
        decision = act_name(int(out.argmax())) if discrete else names.describe_action(out.numpy())
        header = "Most active rules (relative weights):"

    top, lines = [], []
    for rank, r in enumerate(order, start=1):
        rule = by_index[r]
        vote = act_name(int(y[r].argmax())) if discrete else names.describe_action(y[r].numpy())
        conds = " AND ".join(f"{t} [mu={degree[r, j]:.2f}]" for t, j in zip(rule.antecedent, rule.conditions)) \
            or "TRUE (always applicable)"
        if contrib is None:
            extra, c_val = "", None
        elif discrete:
            extra, c_val = f", contribution {float(contrib[r]):+.2f}", float(contrib[r])
        else:
            extra, c_val = f", contribution [{fmt_vec(contrib[r])}]", [float(c) for c in contrib[r]]
        top.append({"rule": rule.index + 1, "weight": float(w[r]), "votes_for": vote, "contribution": c_val,
                    "degrees": [float(degree[r, j]) for j in rule.conditions]})
        lines.append(f"  {rank}. R{rule.index + 1} (weight {float(w[r]):.2f}{extra}, says: {vote}): "
                     f"IF {conds} THEN {rule.consequent}")

    state = ", ".join(f"{n}={v:+.2f}" for n, v in zip(names.features, obs))
    cover = f"Coverage (best rule's absolute firing): {max_firing:.2f}"
    if max_firing < 0.1:
        cover += "  [LOW: state lies outside every rule's region; decision extrapolates from the nearest rule]"
    text = "\n".join([f"State: {state}", f"Decision: {decision}", cover, header] + lines)
    return {"decision": decision, "coverage": max_firing, "top_rules": top, "text": text}
