"""Adapter that wraps any LeRobot checkpoint (ACT, Diffusion, SmolVLA, ...) into my Policy interface.

Notes (LeRobot 0.7):
- a checkpoint is a folder / hub repo with config.json + model.safetensors
  + the saved pre/post processor pipelines (normalization, device, renaming)
- the preprocessor normalizes the observation, the postprocessor un-normalizes the action
- select_action() keeps an internal action queue (action chunking), so reset() matters
"""

import numpy as np
import torch

from lerobot.configs.policies import PreTrainedConfig
from lerobot.envs.utils import preprocess_observation
from lerobot.policies.factory import get_policy_class, make_pre_post_processors

from bench.policy import Policy


class LeRobotPolicy(Policy):
    def __init__(self, path: str, device: str = "cpu"):
        cfg = PreTrainedConfig.from_pretrained(path)
        cfg.pretrained_path = path
        cfg.device = device

        policy_cls = get_policy_class(cfg.type)
        self.policy = policy_cls.from_pretrained(path, config=cfg)
        self.policy.to(device)
        self.policy.eval()

        self.pre, self.post = make_pre_post_processors(
            policy_cfg=cfg,
            pretrained_path=path,
            preprocessor_overrides={"device_processor": {"device": device}},
        )
        self.name = f"lerobot-{cfg.type}"

    def reset(self) -> None:
        self.policy.reset()

    @torch.no_grad()
    def act(self, obs: dict, task: str = "") -> np.ndarray:
        # LeRobot expects batched obs, so I add a batch dim of 1
        batch = preprocess_observation({k: np.asarray(v)[None] for k, v in obs.items()})
        batch["task"] = [task]
        batch = self.pre(batch)
        action = self.policy.select_action(batch)
        action = self.post(action)
        return action.squeeze(0).cpu().numpy()
