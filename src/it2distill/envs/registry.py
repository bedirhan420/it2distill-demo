"""Extra gymnasium ids, so every environment VARIANT is selected by a plain `env_id` string.

`gym.make("LunarLander-v3", continuous=True)` needs kwargs; the rest of the code base only passes ids around,
so the continuous variant gets its own id. Registered on `import it2distill`.
"""
from __future__ import annotations


def register_extra_envs() -> None:
    try:
        import gymnasium as gym
    except ImportError:          # package imported without gymnasium (e.g. docs tooling)
        return
    if "LunarLanderContinuous-v3" not in gym.registry:
        gym.register(id="LunarLanderContinuous-v3",
                     entry_point="gymnasium.envs.box2d.lunar_lander:LunarLander",
                     kwargs={"continuous": True}, max_episode_steps=1000)
