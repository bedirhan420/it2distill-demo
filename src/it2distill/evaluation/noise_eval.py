"""NoiseRobustnessEvaluator: on-policy returns for {policy} x {sigma} x {eval seed} -> tidy DataFrame.

Paired design: for a given (eval_seed, episode) every policy gets the same initial state and the same
noise stream (see GaussianObservationNoise), so differences between policies are not noise-draw luck.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

from it2distill.core.interfaces import Policy

from .rollout import evaluate_returns


class NoiseRobustnessEvaluator:
    def __init__(self, env_id: str, obs_std: np.ndarray, sigmas: Sequence[float], eval_seeds: Sequence[int],
                 n_episodes: int, noise_dims: Optional[Sequence[int]] = None) -> None:
        self.env_id, self.obs_std, self.noise_dims = env_id, obs_std, noise_dims
        self.sigmas, self.eval_seeds, self.n_episodes = sigmas, eval_seeds, n_episodes

    def run(self, policies: Dict[str, Policy], progress: bool = True) -> pd.DataFrame:
        rows = []
        for name, policy in policies.items():
            for sigma in self.sigmas:
                for seed in self.eval_seeds:
                    r = evaluate_returns(policy, self.env_id, float(sigma), self.obs_std,
                                         self.n_episodes, seed, self.noise_dims)
                    rows.append({"policy": name, "sigma": float(sigma), "eval_seed": seed,
                                 "mean_return": float(r.mean())})
            if progress:
                print(f"  evaluated {name}")
        return pd.DataFrame(rows)
