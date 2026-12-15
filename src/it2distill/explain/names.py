"""Human-readable names for features, actions and linguistic term styles (per environment)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import numpy as np

SIGNED, ORDINAL, BINARY = "signed", "ordinal", "binary"


@dataclass(frozen=True)
class ExplainNames:
    features: Sequence[str]
    styles: Sequence[str]                         # one of SIGNED / ORDINAL / BINARY per feature
    action_names: Optional[Sequence[str]] = None  # discrete actions; None -> continuous actions
    output_names: Optional[Sequence[str]] = None  # continuous: names of the action components
    format_action: Optional[Callable[[np.ndarray], str]] = None   # continuous: vector -> readable text

    def describe_action(self, vec) -> str:
        """Readable text for a continuous action vector."""
        v = np.asarray(vec, dtype=float).ravel()
        if self.format_action is not None:
            return self.format_action(v)
        labels = self.output_names or [f"output {i}" for i in range(len(v))]
        return ", ".join(f"{n} {x:+.2f}" for n, x in zip(labels, v))

    def output_label(self, i: int) -> str:
        return self.output_names[i] if self.output_names else f"output {i}"


def _lander_continuous(v: np.ndarray) -> str:
    """LunarLanderContinuous: a[0] main engine (off if <= 0, else 50-100% throttle),
    a[1] lateral engine (left if < -0.5, right if > +0.5, else off)."""
    main = "main engine off" if v[0] <= 0 else f"main engine ON ~{100 * (np.clip(v[0], 0, 1) + 1) / 2:.0f}%"
    side = "side engine off" if abs(v[1]) <= 0.5 else ("fire left engine" if v[1] < 0 else "fire right engine")
    return f"{main}, {side} [raw {v[0]:+.2f}, {v[1]:+.2f}]"


_LANDER_FEATURES = ["x position", "y height", "x velocity", "y velocity", "tilt angle", "angular velocity",
                    "left leg", "right leg"]
_LANDER_STYLES = [SIGNED, ORDINAL, SIGNED, SIGNED, SIGNED, SIGNED, BINARY, BINARY]

_WALKER_FEATURES = (["hull angle", "hull angular velocity", "horizontal velocity", "vertical velocity",
                     "hip 1 angle", "hip 1 speed", "knee 1 angle", "knee 1 speed", "leg 1 contact",
                     "hip 2 angle", "hip 2 speed", "knee 2 angle", "knee 2 speed", "leg 2 contact"]
                    + [f"lidar {i + 1}" for i in range(10)])
_WALKER_STYLES = [SIGNED] * 8 + [BINARY] + [SIGNED] * 4 + [BINARY] + [ORDINAL] * 10

_ENVS = {
    "CartPole-v1": ExplainNames(
        ["cart position", "cart velocity", "pole angle", "pole angular velocity"],
        [SIGNED] * 4, ["push left", "push right"]),
    "LunarLander-v3": ExplainNames(
        _LANDER_FEATURES, _LANDER_STYLES,
        ["do nothing", "fire left engine", "fire main engine", "fire right engine"]),
    "LunarLanderContinuous-v3": ExplainNames(
        _LANDER_FEATURES, _LANDER_STYLES, None, ["main engine", "lateral engine"], _lander_continuous),
    "BipedalWalker-v3": ExplainNames(
        _WALKER_FEATURES, _WALKER_STYLES, None, ["hip 1 torque", "knee 1 torque", "hip 2 torque", "knee 2 torque"]),
    "Pendulum-v1": ExplainNames(
        ["cos(angle)", "sin(angle)", "angular velocity"], [SIGNED] * 3, None, ["torque"]),
}


def names_for_env(env_id: str, obs_dim: int, action_kind: str, action_dim: int) -> ExplainNames:
    """Known environments get curated names; anything else falls back to generic ones."""
    known = _ENVS.get(env_id)
    if (known is not None and len(known.features) == obs_dim
            and (known.action_names is None) == (action_kind == "continuous")):
        return known
    actions = [f"action {i}" for i in range(action_dim)] if action_kind == "discrete" else None
    return ExplainNames([f"x{i}" for i in range(obs_dim)], [ORDINAL] * obs_dim, actions)
