"""Decision-tree baseline trained on exactly the same teacher data as the fuzzy students."""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from it2distill.baselines.students import DecisionTreeStudent
from it2distill.data.dataset import TransitionData


def fit_tree(train: TransitionData, leaves: int, discrete: bool = True, noise_sigma_max: float = 0.0,
             obs_std: Optional[np.ndarray] = None, noise_dims: Optional[Sequence[int]] = None,
             n_noisy_copies: int = 3, seed: int = 0) -> DecisionTreeStudent:
    """Optionally noise-aware: clean data + `n_noisy_copies` noisy copies with per-sample level
    U(0, sigma_max) (same augmentation idea as the fuzzy students -> fair comparison)."""
    x, y = train.obs.astype(np.float64), train.actions
    if noise_sigma_max > 0:
        if obs_std is None:
            raise ValueError("obs_std required for noise-aware trees")
        rng = np.random.default_rng(seed)
        mask = np.ones(len(obs_std))
        if noise_dims is not None:
            mask = np.zeros(len(obs_std))
            mask[list(noise_dims)] = 1.0
        xs, ys = [x], [y]
        for _ in range(n_noisy_copies):
            level = rng.uniform(0, noise_sigma_max, size=(len(x), 1))
            xs.append(x + level * rng.standard_normal(x.shape) * np.asarray(obs_std) * mask)
            ys.append(y)
        x, y = np.concatenate(xs), np.concatenate(ys)
    return DecisionTreeStudent(discrete, leaves, seed).fit(x, y)
