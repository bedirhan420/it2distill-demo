"""Is the IT2 interval a usable UNCERTAINTY signal?  (the premise of 'FOU-guided' active distillation / shielding)

Signals computed per state (higher = more uncertain):
  interval_width      IT2 only: sum_a |y_up - y_lo| with y_lo / y_up the weighted averages under the LOWER / UPPER
                      firing strengths (the width of the type-reduced output interval); exactly 0 for T1
  firing_log_width    IT2 only: max_r (log f_up - log f_lo)
  neg_log_coverage    -log of the best rule's absolute firing (model-agnostic; T1 has it too)
  weight_entropy      entropy of the normalised rule weights (model-agnostic)
  one_minus_conf      1 - max softmax probability (discrete only; the standard black-box baseline)

Two questions per signal:
  OOD   AUROC for telling CLEAN states from NOISY states (sigma levels), common random numbers
  ERROR Spearman rho between the signal and the student-vs-teacher action error on the NOISY states
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from it2distill.evaluation.offline import OfflineEvaluator
from it2distill.fuzzy.model import FuzzyPolicyNet


@torch.no_grad()
def uncertainty_signals(model: FuzzyPolicyNet, obs: np.ndarray, discrete: bool) -> dict:
    model.eval()
    o = torch.as_tensor(obs, dtype=torch.float32)
    y = model.consequent(model._standardize(o))
    lo, up = model.log_firing_strengths(o)
    mid = torch.logaddexp(lo, up) - math.log(2.0)
    w = torch.softmax(mid, 1)
    out = (w.unsqueeze(-1) * y).sum(1)
    y_lo, y_up = (torch.softmax(t, 1).unsqueeze(-1) * y for t in (lo, up))
    sig = {"interval_width": (y_up.sum(1) - y_lo.sum(1)).abs().sum(1).numpy(),
           "firing_log_width": (up - lo).amax(1).numpy(),
           "neg_log_coverage": (-mid.amax(1)).numpy(),
           "weight_entropy": (-(w * torch.log(w + 1e-9)).sum(1)).numpy()}
    if discrete:
        sig["one_minus_conf"] = (1 - torch.softmax(out, 1).max(1).values).numpy()
    return sig


def _auroc(clean: np.ndarray, noisy: np.ndarray) -> float:
    if np.std(clean) + np.std(noisy) == 0:
        return float("nan")                                   # constant signal (e.g. interval width of a T1 model)
    return float(roc_auc_score(np.r_[np.zeros(len(clean)), np.ones(len(noisy))], np.r_[clean, noisy]))


def _rho(signal: np.ndarray, error: np.ndarray) -> float:
    if np.std(signal) == 0 or np.std(error) == 0:
        return float("nan")
    return float(spearmanr(signal, error).correlation)


def evaluate_signals(model: FuzzyPolicyNet, obs: np.ndarray, teacher_actions: np.ndarray, kind: str,
                     obs_std: np.ndarray, noise_dims: Optional[Sequence[int]], sigmas: Sequence[float],
                     noise_seed: int = 0) -> pd.DataFrame:
    """One row per (sigma > 0, signal): OOD AUROC and error Spearman rho."""
    discrete = kind == "discrete"
    ev = OfflineEvaluator(kind, obs_std, noise_dims)
    clean = uncertainty_signals(model, obs, discrete)
    rows = []
    for sigma in sigmas:
        if sigma <= 0:
            continue
        noisy_obs = ev.noisy_obs(obs, float(sigma), noise_seed)
        noisy = uncertainty_signals(model, noisy_obs, discrete)
        with torch.no_grad():
            out = model(torch.as_tensor(noisy_obs, dtype=torch.float32)).numpy()
        if discrete:
            error = (out.argmax(1) != teacher_actions).astype(float)
        else:
            error = ((out - teacher_actions.reshape(len(obs), -1)) ** 2).sum(1)
        for name in noisy:
            rows.append({"sigma": float(sigma), "signal": name, "ood_auroc": _auroc(clean[name], noisy[name]),
                         "error_spearman": _rho(noisy[name], error)})
    return pd.DataFrame(rows)
