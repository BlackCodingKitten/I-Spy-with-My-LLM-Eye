import numpy as np
from mesa.experimental.continuous_space import ContinuousSpaceAgent


class Agent(ContinuousSpaceAgent):
    def __init__(self, model, space, position, direction) -> None:
        super().__init__(space, model)
        self.position = np.array(position, dtype=float, copy=True)
        self.direction = np.array(direction, dtype=float, copy=True)

    def step(self) -> None:
        raise NotImplementedError
