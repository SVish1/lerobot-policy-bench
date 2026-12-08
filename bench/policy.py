"""Common policy interface for this repo.

Every policy I want to compare (my own BC policy, LeRobot checkpoints, a random
baseline) gets wrapped so that the eval loop only ever calls reset() and act().
That way the eval code does not care where the policy came from.
"""

from abc import ABC, abstractmethod

import numpy as np


class Policy(ABC):
    name = "base"

    @abstractmethod
    def reset(self) -> None:
        """Called at the start of every episode (clears action queues etc.)."""

    @abstractmethod
    def act(self, obs: dict, task: str = "") -> np.ndarray:
        """Takes one raw env observation, returns one action as a numpy array."""
