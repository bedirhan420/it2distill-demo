"""One call that produces every explanation artifact of a trained student (used by scripts/06)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from it2distill.fuzzy.model import FuzzyPolicyNet

from .faithfulness import (coverage, rule_concentration, top_contributor_r2, top_contributor_sufficiency,
                           top_rule_agreement, weighted_vote_agreement)
from .linguistic import LinguisticLabeler
from .literature_metrics import asg, frad, fsc
from .local import explain_instance
from .names import ExplainNames
from .report import to_latex, write_markdown
from .rule_extractor import RuleExtractor


def explain_student(model: FuzzyPolicyNet, x_train: np.ndarray, x_eval: np.ndarray, names: ExplainNames,
                    out_dir: Path, n_terms: int = 5, dont_care_bins: int = 4, n_examples: int = 3, min_effect: float = 0.05,
                    min_support: float = 0.005, title: str = "Extracted rule base", plots: bool = True) -> dict:
    """Writes rules.md, rules.tex, explanations.txt, explain_metrics.json (+ membership.png)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    extractor = RuleExtractor(dont_care_bins, min_effect)
    labeler = LinguisticLabeler(names, x_train, n_terms)
    all_rules = extractor.extract(model, labeler, x_train, names)
    # Dead rules (mean weight ~ 0) explain nothing: remove them and report the ACTIVE rule count.
    dead = sorted(r.index for r in all_rules if r.support < min_support)
    full_model = model
    if dead:
        import copy
        model = copy.deepcopy(model)
        keep = torch.ones(model.n_rules(), dtype=torch.bool)
        keep[dead] = False
        model.prune_rules(keep)
    rules = [r for r in all_rules if r.support >= min_support]
    with torch.no_grad():
        probe = torch.as_tensor(x_eval[:5000], dtype=torch.float32)
        a_full, a_pruned = full_model(probe), model(probe)
        pruned_agreement = (float((a_full.argmax(1) == a_pruned.argmax(1)).float().mean())
                            if names.action_names is not None
                            else float(1.0 - ((a_full - a_pruned) ** 2).sum() / (((a_full - a_full.mean(0)) ** 2).sum() + 1e-12)))

    note = ("The model's decision is a weighted blend of ALL rules; each state is mostly decided by its "
            "few most active rules (see support / dominance).")
    write_markdown(rules, out_dir / "rules.md", title, note)
    (out_dir / "rules.tex").write_text(to_latex(rules))

    # local explanations: discrete -> first evaluation state for each distinct predicted action;
    # continuous -> states at the 10% / 50% / 90% quantile of the first action component
    with torch.no_grad():
        pred = model(torch.as_tensor(x_eval[:5000], dtype=torch.float32))
    if names.action_names is not None:
        chosen, seen = [], set()
        for i, a in enumerate(pred.argmax(1).numpy()):
            if int(a) not in seen:
                seen.add(int(a))
                chosen.append(i)
            if len(chosen) >= n_examples:
                break
    else:
        order = np.argsort(pred[:, 0].numpy())
        chosen = [int(order[int(q * (len(order) - 1))]) for q in np.linspace(0.1, 0.9, n_examples)]
    blocks = [explain_instance(model, x_eval[i], rules, names)["text"] for i in chosen]
    (out_dir / "explanations.txt").write_text("\n\n".join(blocks) + "\n")

    sample = x_eval[:5000]
    common = {**extractor.complexity(rules), **rule_concentration(model, sample), **coverage(model, sample),
              "frad": frad(model, sample), "fsc": fsc(model, sample), "asg": asg(model)}
    if names.action_names is not None:
        specific = {"top1_rule_agreement": top_rule_agreement(model, sample, 1),
                    "top2_rule_agreement": top_rule_agreement(model, sample, 2),
                    "top3_rule_agreement": top_rule_agreement(model, sample, 3),
                    "weighted_vote_agreement": weighted_vote_agreement(model, sample),
                    "top1_sufficiency": top_contributor_sufficiency(model, sample, 1),
                    "top2_sufficiency": top_contributor_sufficiency(model, sample, 2),
                    "top3_sufficiency": top_contributor_sufficiency(model, sample, 3)}
    else:   # continuous: explanation fidelity is an R^2, not an agreement rate
        specific = {"top1_contrib_r2": top_contributor_r2(model, sample, 1),
                    "top2_contrib_r2": top_contributor_r2(model, sample, 2),
                    "top3_contrib_r2": top_contributor_r2(model, sample, 3)}
    metrics = {**common, **specific, "n_rules_total": len(all_rules), "n_active_rules": len(rules),
               "dead_rule_ids": [i + 1 for i in dead], "pruned_vs_full": pruned_agreement}
    (out_dir / "explain_metrics.json").write_text(json.dumps(metrics, indent=2))

    if plots:
        from it2distill.evaluation.plots import plot_membership_functions
        plot_membership_functions(model, names, out_dir / "membership.png")
    return {"rules": rules, "metrics": metrics, "examples": blocks}
