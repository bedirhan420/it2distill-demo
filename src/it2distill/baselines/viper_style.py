"""VIPER-style decision tree: DAgger rounds + criticality-weighted resampling.

NOT exact VIPER (Bastani et al. 2018). VIPER weights states by the teacher's Q-value gap, which a PPO
teacher does not have. Here, for DISCRETE actions, the weight is the teacher's action-probability gap
(max p - min p): states where the teacher is decisive count more. For continuous actions there is no
analogue, so states are weighted uniformly (plain DAgger). The best round is picked on episodes whose
seeds are disjoint from the final evaluation.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from it2distill.baselines.students import DecisionTreeStudent
from it2distill.data.dataset import TransitionData
from it2distill.envs.factory import make_env
from it2distill.evaluation.rollout import evaluate_returns

_SELECTION_SEED = 99          # model-selection episodes; the final evaluation uses seed 0


def _criticality(teacher, obs: np.ndarray, discrete: bool) -> np.ndarray:
    if not discrete:
        return np.ones(len(obs))
    p = teacher.soft_targets(obs)
    return np.maximum(p.max(1) - p.min(1), 1e-3)


def _rollout_states(env_id: str, student, n_steps: int, seed: int) -> np.ndarray:
    env = make_env(env_id)
    states, ep, obs = [], 0, None
    done = True
    while len(states) < n_steps:
        if done:
            obs, _ = env.reset(seed=seed + ep)
            ep, done = ep + 1, False
        states.append(obs)
        obs, _, term, trunc, _ = env.step(student.act(obs))
        done = term or trunc
    env.close()
    return np.asarray(states, dtype=np.float32)


def fit_viper_style_tree(env_id: str, teacher, train: TransitionData, leaves: int, discrete: bool,
                         rounds: int = 10, steps_per_round: int = 10_000, select_episodes: int = 5,
                         weighted: bool = True, seed: int = 0, verbose: bool = False
                         ) -> tuple[DecisionTreeStudent, list[dict]]:
    rng = np.random.default_rng(seed)
    obs, y = train.obs.astype(np.float32), train.actions
    w = _criticality(teacher, obs, discrete) if weighted else np.ones(len(obs))

    def fit(o, labels, weights):
        n = len(o)
        idx = rng.choice(n, size=min(n, len(train)), replace=True, p=weights / weights.sum())
        return DecisionTreeStudent(discrete, leaves, seed).fit(o[idx].astype(np.float64), labels[idx])

    tree = fit(obs, y, w)
    best, best_ret, history = tree, -np.inf, []
    for r in range(rounds + 1):
        ret = float(evaluate_returns(tree, env_id, 0.0, None, select_episodes, seed=_SELECTION_SEED).mean())
        history.append({"round": r, "selection_return": ret, "n_samples": len(obs)})
        if verbose:
            print(f"    viper-style round {r:>2}: selection return {ret:8.1f}  (data {len(obs)})", flush=True)
        if ret > best_ret:
            best, best_ret = tree, ret
        if r == rounds:
            break
        new = _rollout_states(env_id, tree, steps_per_round, seed=10_000 + 1000 * r)
        lab = teacher.act_batch(new)
        obs = np.concatenate([obs, new])
        y = np.concatenate([y, lab.astype(y.dtype)])
        w = np.concatenate([w, _criticality(teacher, new, discrete) if weighted else np.ones(len(new))])
        tree = fit(obs, y, w)
    return best, history
