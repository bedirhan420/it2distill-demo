"""Student artifacts: run labelling, directory layout, save / load.

Layout:  <teacher_dir>/students/<run_name>/seed<k>/{model.pt, history.csv, offline_eval.csv,
                                                      student_meta.json}
`student_meta.json` is written LAST = completion marker.
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import torch

from it2distill.config.schema import ExperimentConfig, FuzzyConfig
from it2distill.core.types import ActionSpec, Standardization
from it2distill.fuzzy.builder import FuzzyPolicyBuilder
from it2distill.fuzzy.model import FuzzyPolicyNet

META_FILE = "student_meta.json"


def run_label(cfg: ExperimentConfig) -> str:
    """Readable, unique-enough folder name for a configuration (used when run_name == 'auto')."""
    f, t = cfg.fuzzy, cfg.train
    label = f"{f.membership}-{f.reducer}-r{f.n_rules}-o{f.consequent_order}"
    if f.binary_dims:
        label += "-bin"
    if f.consequent_bound > 0:
        label += f"-cb{f.consequent_bound:g}"
    if f.max_sigma > 0:
        label += f"-ms{f.max_sigma:g}"
    if t.train_noise_sigma > 0:
        label += f"-ns{t.train_noise_sigma:g}"
    for tag, value in (("cov", t.lambda_coverage), ("fou", t.lambda_fou), ("sp", t.lambda_sparsity)):
        if value > 0:
            label += f"-{tag}{value:g}"
    return label


def resolve_run_name(cfg: ExperimentConfig) -> str:
    return run_label(cfg) if cfg.run_name == "auto" else cfg.run_name


def student_dir(teacher_directory: Path, run_name: str, student_seed: int) -> Path:
    return Path(teacher_directory) / "students" / run_name / f"seed{student_seed}"


def is_student_done(directory: Path) -> bool:
    return (Path(directory) / META_FILE).exists()


def save_student(directory: Path, model: FuzzyPolicyNet, meta: dict, history: list,
                 offline_eval: pd.DataFrame) -> None:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), directory / "model.pt")
    pd.DataFrame(history).to_csv(directory / "history.csv", index=False)
    offline_eval.to_csv(directory / "offline_eval.csv", index=False)
    (directory / META_FILE).write_text(json.dumps(meta, indent=2, default=_jsonable))


def load_student(directory: Path) -> Tuple[FuzzyPolicyNet, dict]:
    """Rebuild the architecture from the stored config and load the weights (standardisation
    buffers are part of the state dict, so no data is needed)."""
    directory = Path(directory)
    meta = json.loads((directory / META_FILE).read_text())
    spec = ActionSpec.from_meta(meta)
    d = meta["obs_dim"]
    placeholder = Standardization(np.zeros(d), np.ones(d))
    model = (FuzzyPolicyBuilder(d, spec, placeholder)
             .with_config(FuzzyConfig(**meta["fuzzy_config"])).build())
    model.load_state_dict(torch.load(directory / "model.pt", map_location="cpu"))
    return model.eval(), meta


def config_dict(obj) -> dict:
    return dataclasses.asdict(obj)


def _jsonable(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")
