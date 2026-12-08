"""Gym-style wrapper around PandaPickEnv from my bc-manipulation repo.

It returns observations with the keys LeRobot expects for a single camera env
("pixels" + "agent_pos"), so a policy trained on the converted dataset
(scripts/convert_bc_demos.py) runs here without any renaming.

Set BC_MANIP_ROOT to where bc-manipulation is cloned (default: ../bc-manipulation).
Rendering needs MUJOCO_GL=egl on a headless machine.
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import gymnasium as gym
import numpy as np

BC_ROOT = Path(os.environ.get("BC_MANIP_ROOT", Path(__file__).resolve().parents[2] / "bc-manipulation"))
sys.path.append(str(BC_ROOT / "envs"))

PROPRIO_DIM = 11


class PandaPickGym:
    def __init__(self, max_steps=300):
        try:
            from panda_env import PandaPickEnv
        except ImportError as e:
            raise ImportError(f"could not import PandaPickEnv from {BC_ROOT}, set BC_MANIP_ROOT") from e

        self.env = PandaPickEnv(max_steps=max_steps)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)
        self._last_image = None

    def _wrap(self, state):
        self._last_image = self.env.render()
        return {"pixels": self._last_image, "agent_pos": state[:PROPRIO_DIM].astype(np.float32)}

    def reset(self, seed=None):
        state = self.env.reset(seed=seed)
        return self._wrap(state), {}

    def step(self, action):
        state, success, timeout = self.env.step(np.asarray(action, dtype=np.float32))
        # same success rule as bc-manipulation: cube lifted 8 cm
        return self._wrap(state), float(success), bool(success), bool(timeout), {"is_success": bool(success)}

    def render(self):
        return self._last_image

    def close(self):
        self.env.close()
