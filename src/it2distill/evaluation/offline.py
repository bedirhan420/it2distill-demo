"""Offline (dataset-level) fidelity under input noise, with EPISODE-level bootstrap CIs.

fidelity(sigma) compares the student's action on the NOISY observation with the teacher's action on
the CLEAN observation (the label stored in the dataset). The noise realisation z is fixed per
(split, noise_seed) and only scaled by sigma (common random numbers), so every method sees exactly
the same perturbation -> paired comparisons are valid and curves are smooth.

Steps inside an episode are strongly correlated, so CIs resample whole EPISODES, never steps.
numpy/pandas only (no torch) -> easy to test.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd

from it2distill.core.interfaces import Policy
from it2distill.data.dataset import TransitionData


def _episode_sums(values: np.ndarray, episode_id: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    _, inv = np.unique(episode_id, return_inverse=True)
    return np.bincount(inv, weights=values), np.bincount(inv).astype(float)


def _bootstrap_ratio(num: np.ndarray, den: np.ndarray, n_resamples: int, rng: np.random.Generator):
    idx = rng.integers(0, len(num), size=(n_resamples, len(num)))
    return num[idx].sum(1) / den[idx].sum(1)


_NOISE_SEED_OFFSET = 7_654_321   # decorrelate from any dataset/rng that happens to use the same small seed


class OfflineEvaluator:
    def __init__(self, action_kind: str, obs_std: np.ndarray, noise_dims: Optional[Sequence[int]] = None,
                 n_resamples: int = 2000, seed: int = 0) -> None:
        self.kind = action_kind
        std = np.asarray(obs_std, dtype=np.float64)
        mask = np.ones_like(std)
        if noise_dims is not None:
            mask = np.zeros_like(std)
            mask[list(noise_dims)] = 1.0
        self.scale = std * mask
        self.n_resamples, self.seed = n_resamples, seed

    def noisy_obs(self, obs: np.ndarray, sigma: float, noise_seed: int) -> np.ndarray:
        z = np.random.default_rng(noise_seed + _NOISE_SEED_OFFSET).standard_normal(obs.shape)   # same z for every sigma
        return (obs + sigma * self.scale * z).astype(obs.dtype)

    def evaluate(self, policy: Policy, data: TransitionData, sigmas: Sequence[float],
                 split: str = "test", noise_seed: int = 0) -> pd.DataFrame:
        rng = np.random.default_rng(self.seed)
        rows = []
        for sigma in sigmas:
            pred = np.asarray(policy.act_batch(self.noisy_obs(data.obs, float(sigma), noise_seed)))
            if self.kind == "discrete":
                num, den = _episode_sums((pred == data.actions).astype(float), data.episode_id)
                point = num.sum() / den.sum()
                boots = _bootstrap_ratio(num, den, self.n_resamples, rng)
            else:
                pred = pred.reshape(len(data), -1)                 # (N,) -> (N,1): never broadcast (N,) vs (N,1)
                err = ((pred - data.actions.reshape(len(data), -1)) ** 2).sum(1)
                var = float(data.actions.reshape(len(data), -1).var(0).sum()) + 1e-12
                num, den = _episode_sums(err, data.episode_id)
                point = 1.0 - num.sum() / den.sum() / var
                boots = 1.0 - _bootstrap_ratio(num, den, self.n_resamples, rng) / var
            rows.append({"split": split, "sigma": float(sigma), "fidelity": float(point),
                         "ci_lo": float(np.quantile(boots, 0.025)), "ci_hi": float(np.quantile(boots, 0.975)),
                         "n_steps": len(data), "n_episodes": data.n_episodes})
        return pd.DataFrame(rows)
