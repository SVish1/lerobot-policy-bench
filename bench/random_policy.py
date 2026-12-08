import numpy as np

from bench.policy import Policy


class RandomPolicy(Policy):
    """Baseline: samples from the action space. Every real policy should beat this."""

    name = "random"

    def __init__(self, action_space, seed: int = 0):
        self.action_space = action_space
        self.action_space.seed(seed)

    def reset(self) -> None:
        pass

    def act(self, obs: dict, task: str = "") -> np.ndarray:
        return np.asarray(self.action_space.sample(), dtype=np.float32)
