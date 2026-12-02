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

    Available Mesa interfaces (operations, not prescribed behavior):
    - self.position (self.pos is a read alias): the current position. Assign a new
      vector through self.position; the space maintains the spatial index.
    - self.get_neighbors_in_radius(radius=r): returns (agents, distances),
      with distances aligned with the returned sequence of agents.
    - self.space.calculate_difference_vector(self.position, agents=agents):
      returns displacement vectors using the space's topology.
    - self.space.size and self.space.torus describe the environment.
    - self.model.agents exposes the population; self.random and
      self.model.rng are the environment's seeded RNGs.
    - The environment activates step() sequentially in shuffled order.
    - Do not assume any additional private state or externally supplied
      behavioral parameters. Keep neighbors as actual agent references.
    """

    def __init__(self, model, space, position, direction) -> None:
        super().__init__(space, model)
        self.position = np.array(position, dtype=float, copy=True)
        self.direction = np.array(direction, dtype=float, copy=True)
        self.neighbors = []
        self.angle = 0.0

    def step(self) -> None:
        raise NotImplementedError
