"""Shared lightweight value objects (no heavy dependencies)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Tuple

import numpy as np

ActionKind = Literal["discrete", "continuous"]


@dataclass(frozen=True)
class ActionSpec:
    """Describes the action space; drives loss / head / metric selection (no if-chains elsewhere).

    discrete   : dim = number of actions; the student outputs logits.
    continuous : dim = action-vector size; the student outputs the action itself; low/high are the
                 environment bounds (used to clip the student's actions at inference).
    """
    kind: ActionKind
    dim: int
    low: Optional[Tuple[float, ...]] = None
    high: Optional[Tuple[float, ...]] = None

    @classmethod
    def from_meta(cls, meta: dict) -> "ActionSpec":
        low, high = meta.get("action_low"), meta.get("action_high")
        return cls(meta["action_kind"], int(meta["action_dim"]),
                   None if low is None else tuple(float(v) for v in low),
                   None if high is None else tuple(float(v) for v in high))

    def to_meta(self) -> dict:
        return {"action_kind": self.kind, "action_dim": self.dim,
                "action_low": None if self.low is None else list(self.low),
                "action_high": None if self.high is None else list(self.high)}


@dataclass(frozen=True)
class Standardization:
    """Per-feature statistics estimated on the TRAIN split only (avoid leakage)."""
    mean: np.ndarray
    std: np.ndarray
