import numpy as np
from mesa.experimental.continuous_space import ContinuousSpaceAgent


class Agent(ContinuousSpaceAgent):
    """Continuous-space agent interface contract.

    Required state attributes:
    - self.position: 2D numpy float array of spatial coordinates in self.space.
    - self.direction: 2D numpy float array of movement direction.
    - self.neighbors: list of perceived neighboring agents (excluding self)
      updated at each step for external observers.
    - self.angle: float heading angle in degrees maintained by the model.
    """

    def __init__(self, model, space, position, direction) -> None:
        super().__init__(space, model)
        self.position = np.array(position, dtype=float, copy=True)
        self.direction = np.array(direction, dtype=float, copy=True)
        self.neighbors = []
        self.angle = 0.0

    def step(self) -> None:
        raise NotImplementedError