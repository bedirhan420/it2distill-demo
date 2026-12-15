"""Facade over the distillation stage: data -> student -> offline evaluation -> artifacts.

Teacher training and data collection stay in scripts 01/02 (they are one-off, per-teacher jobs);
this class owns the many-run part (students x seeds x ablations).
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd
import torch

from it2distill.config.schema import ExperimentConfig
from it2distill.core.seeding import seed_everything
from it2distill.core.types import ActionSpec
from it2distill.data.augment import GaussianAugment
from it2distill.data.repository import data_dir, load_splits
from it2distill.data.torch_dataset import make_loader
from it2distill.distill.artifacts import (config_dict, is_student_done, resolve_run_name, save_student,
                                          student_dir)
from it2distill.distill.callbacks import EarlyStopping, HistoryLogger
from it2distill.distill.losses import LOSS_REGISTRY, default_loss_name
from it2distill.distill.regularizers import (CompositeRegularizer, CoverageRegularizer, FOURegularizer,
                                             RuleSparsityRegularizer)
from it2distill.distill.trainer import DistillationTrainer
from it2distill.evaluation.offline import OfflineEvaluator
from it2distill.evaluation.policy_adapters import TorchPolicy
from it2distill.evaluation.rollout import evaluate_returns
from it2distill.fuzzy.builder import FuzzyPolicyBuilder
from it2distill.teacher.paths import teacher_dir


_DATA_KEYS = ("n_steps", "behavior_mix", "collection_epsilon", "behavior_noise_sigmas", "splits")


def _check_data_consistency(cfg: ExperimentConfig, dmeta: dict) -> None:
    """Students read the dataset that is ALREADY on disk. A data.* override that differs from the
    settings the dataset was collected with would silently change nothing -> fail loudly instead."""
    stored = dmeta.get("data_config", {})
    for key in _DATA_KEYS:
        if key in stored and list(np.atleast_1d(stored[key])) != list(np.atleast_1d(getattr(cfg.data, key))):
            raise ValueError(
                f"data.{key}={getattr(cfg.data, key)!r} differs from the collected dataset ({stored[key]!r}). "
                "Distillation does not re-collect data: re-run `make data-force` with that setting "
                "(data-level ablations need their own dataset) or drop the override.")


class ExperimentPipeline:
    def __init__(self, cfg: ExperimentConfig) -> None:
        self.cfg = cfg
        self.run_name = resolve_run_name(cfg)

    # ------------------------------------------------------------------ helpers
    def student_path(self, teacher_seed: int, student_seed: int) -> Path:
        return student_dir(teacher_dir(self.cfg.out_dir, self.cfg.name, teacher_seed),
                           self.run_name, student_seed)

    def _regularizer(self):
        t = self.cfg.train
        if t.lambda_overlap > 0:
            raise NotImplementedError("OverlapRegularizer is not implemented yet (WP4)")
        parts = []
        if t.lambda_fou > 0:
            parts.append(FOURegularizer(t.lambda_fou))
        if t.lambda_sparsity > 0:
            parts.append(RuleSparsityRegularizer(t.lambda_sparsity))
        if t.lambda_coverage > 0:
            parts.append(CoverageRegularizer(t.lambda_coverage, t.coverage_target))
        return CompositeRegularizer(parts) if parts else None

    # ------------------------------------------------------------------ main entry
    def distill_student(self, teacher_seed: int, student_seed: int, force: bool = False,
                        rollout_episodes: int = 0) -> Path:
        cfg, t = self.cfg, self.cfg.train
        out = self.student_path(teacher_seed, student_seed)
        if is_student_done(out) and not force:
            return out

        splits, dmeta = load_splits(data_dir(teacher_dir(cfg.out_dir, cfg.name, teacher_seed)))
        _check_data_consistency(cfg, dmeta)
        spec = ActionSpec.from_meta(dmeta)
        obs_dim, obs_std, noise_dims = dmeta["obs_dim"], np.asarray(dmeta["obs_std"]), dmeta["noise_dims"]

        seed_everything(student_seed, deterministic=False)
        std = splits.train.standardization()                         # statistics from TRAIN only
        y_init = np.eye(spec.dim)[splits.train.actions] if spec.kind == "discrete" else splits.train.actions
        model = FuzzyPolicyBuilder.from_config(cfg.fuzzy, obs_dim, spec, std, splits.train.obs, y_init,
                                               seed=student_seed)

        loss_name = default_loss_name(spec) if t.loss == "auto" else t.loss
        use_soft = loss_name == "kl_soft"
        train_loader = make_loader(splits.train, spec, t.batch_size, True, student_seed, use_soft)
        val_loader = make_loader(splits.val, spec, t.batch_size, False, 0, use_soft)
        augment = GaussianAugment(t.train_noise_sigma, obs_std, noise_dims) if t.train_noise_sigma > 0 else None
        history = HistoryLogger()
        trainer = DistillationTrainer(model, LOSS_REGISTRY.create(loss_name), t, self._regularizer(),
                                      augment, [EarlyStopping(t.patience), history])
        trainer.fit(train_loader, val_loader)
        model.eval()

        # ---- offline evaluation: val (clean) + test (noise sweep) ----------
        evaluator = OfflineEvaluator(spec.kind, obs_std, noise_dims, seed=student_seed)
        policy = TorchPolicy(model, spec)
        offline = pd.concat([
            evaluator.evaluate(policy, splits.val, [0.0], split="val"),
            evaluator.evaluate(policy, splits.test, cfg.eval.noise_sigmas, split="test"),
        ], ignore_index=True)

        meta = {
            "teacher_seed": teacher_seed, "student_seed": student_seed, "run_name": self.run_name,
            "env_id": cfg.env.env_id, "obs_dim": obs_dim, **spec.to_meta(),
            "fuzzy_config": config_dict(cfg.fuzzy), "train_config": config_dict(t),
            "n_rules": model.n_rules(), "n_parameters": model.n_parameters(),
            "epochs_run": len(history.history),
            "best_val_loss": min(h["val_loss"] for h in history.history),
            "final_fou_width": float(model.fou_width().detach()),
            "clean_test_fidelity": float(offline[(offline.split == "test") & (offline.sigma == 0.0)].fidelity.iloc[0]),
        }
        if rollout_episodes > 0:   # sanity check: the student actually controls the environment
            meta["rollout_clean_return"] = float(evaluate_returns(
                policy, cfg.env.env_id, 0.0, None, rollout_episodes, seed=0).mean())
        save_student(out, model, meta, history.history, offline)
        return out

    def run_all_seeds(self, teacher_seeds: Optional[Sequence[int]] = None,
                      student_seeds: Optional[Sequence[int]] = None, force: bool = False,
                      rollout_episodes: int = 0) -> pd.DataFrame:
        """Distil every (teacher, student) seed pair; return all offline results as one tidy frame."""
        frames = []
        for ts in (teacher_seeds if teacher_seeds is not None else self.cfg.teacher.seeds):
            for ss in (student_seeds if student_seeds is not None else self.cfg.train.student_seeds):
                out = self.distill_student(ts, ss, force, rollout_episodes)
                df = pd.read_csv(out / "offline_eval.csv")
                df.insert(0, "student_seed", ss)
                df.insert(0, "teacher_seed", ts)
                df.insert(0, "run_name", self.run_name)
                frames.append(df)
        return pd.concat(frames, ignore_index=True)
