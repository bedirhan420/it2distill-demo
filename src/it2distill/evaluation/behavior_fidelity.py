"""Behaviour-level fidelity: does the student BEHAVE like the teacher over whole episodes?

Single-step action agreement (offline fidelity) is measured on the teacher's own state distribution.
Here the STUDENT drives the environment, which exposes compounding errors:
  * on_policy_agreement : teacher's action on the CLEAN state vs student's action on the (noisy) state,
                          over the states the STUDENT visits. Discrete: same action. Continuous: share of action
                          components within `action_tol` of the teacher's (default 0.2 = 10% of a [-1, 1] range)
  * action_rmse         : continuous only, RMS difference between student and teacher actions
  * return / return_gap : student return, and teacher return from the SAME start and noise stream
  * dtw                 : Dynamic Time Warping distance between the two state trajectories
                          (states standardised by the teacher's state std; normalised by path length)
  * episode length      : survival time of both
Teacher and student see the same initial state and the same noise stream (paired design).
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd

from it2distill.core.interfaces import Policy
from it2distill.data.behaviors import _ObsNoise
from it2distill.envs.factory import make_env

_NOISE_OFFSET = 424_242


def dtw_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Classic DTW with Euclidean local cost; returns cost / (len(a) + len(b)) so lengths are comparable."""
    n, m = len(a), len(b)
    cost = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
    acc = np.full((n + 1, m + 1), np.inf)
    acc[0, 0] = 0.0
    for i in range(1, n + 1):
        prev, cur, c = acc[i - 1], acc[i], cost[i - 1]
        for j in range(1, m + 1):
            cur[j] = c[j - 1] + min(prev[j], cur[j - 1], prev[j - 1])
    return float(acc[n, m] / (n + m))


def _episode(policy: Policy, env, seed: int, sigma: float, noise: Optional[_ObsNoise], teacher: Policy,
             action_tol: float):
    """Roll out `policy`; also record the teacher's action on the CLEAN state at every visited state."""
    rng = np.random.default_rng(seed + _NOISE_OFFSET)
    obs, _ = env.reset(seed=seed)
    states, agree, sq_err, total, done = [], [], [], 0.0, False
    while not done:
        seen = noise.apply(obs, sigma, rng) if (noise is not None and sigma > 0) else obs
        a, t = np.asarray(policy.act(seen)), np.asarray(teacher.act(obs))
        if t.ndim == 0:                                            # discrete
            agree.append(float(int(a) == int(t)))
        else:                                                      # continuous
            agree.append(float(np.mean(np.abs(a - t) <= action_tol)))   # share of components within tolerance
            sq_err.append(float(np.mean((a - t) ** 2)))
        states.append(obs)
        obs, r, term, trunc, _ = env.step(a if t.ndim else int(a))
        total, done = total + r, term or trunc
    rmse = float(np.sqrt(np.mean(sq_err))) if sq_err else float("nan")
    return np.asarray(states), float(np.mean(agree)), total, rmse


def evaluate_behavior(student: Policy, teacher: Policy, env_id: str, n_episodes: int, seed: int,
                      sigma: float = 0.0, obs_std: Optional[np.ndarray] = None,
                      noise_dims: Optional[Sequence[int]] = None, dtw_steps: int = 200,
                      action_tol: float = 0.2) -> pd.DataFrame:
    if sigma > 0 and obs_std is None:
        raise ValueError("obs_std required when sigma > 0")
    noise = _ObsNoise(obs_std, noise_dims) if obs_std is not None else None
    scale = np.maximum(np.asarray(obs_std if obs_std is not None else 1.0, dtype=float), 1e-6)
    env, rows = make_env(env_id), []
    for ep in range(n_episodes):
        ep_seed = seed * 10_000 + ep
        s_states, s_agree, s_ret, s_rmse = _episode(student, env, ep_seed, sigma, noise, teacher, action_tol)
        t_states, _, t_ret, _ = _episode(teacher, env, ep_seed, sigma, noise, teacher, action_tol)
        k = dtw_steps
        rows.append({"episode": ep, "sigma": sigma, "student_return": s_ret, "teacher_return": t_ret,
                     "return_gap": t_ret - s_ret, "student_len": len(s_states), "teacher_len": len(t_states),
                     "on_policy_agreement": s_agree, "action_rmse": s_rmse,
                     "dtw": dtw_distance(s_states[:k] / scale, t_states[:k] / scale)})
    env.close()
    return pd.DataFrame(rows)
