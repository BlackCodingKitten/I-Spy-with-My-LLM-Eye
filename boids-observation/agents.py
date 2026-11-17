"""Individual Boid dynamics, based on Mesa's Boid Flockers example."""

import numpy as np
from mesa.experimental.continuous_space import ContinuousSpaceAgent


class Boid(ContinuousSpaceAgent):
    """An agent steered by the directions and positions of nearby agents."""

    def __init__(self, model, space, position, direction, *, speed, vision,
                 separation, cohere, separate, match):
        super().__init__(space, model)
        self.position = np.asarray(position, dtype=float)
        direction = np.asarray(direction, dtype=float)
        magnitude = np.linalg.norm(direction)
        self.direction = direction / magnitude if magnitude > 1e-12 else np.array([1.0, 0.0])
        self.speed = float(speed)
        self.vision = float(vision)
        self.separation = float(separation)
        self.cohere_factor = float(cohere)
        self.separate_factor = float(separate)
        self.match_factor = float(match)
        self.neighbors = []
        self.angle = 0.0

    def step(self):
        nearby, distances = self.get_neighbors_in_radius(radius=self.vision)
        # Avoid any assumption about whether Mesa includes the querying agent.
        pairs = [(agent, distance) for agent, distance in zip(nearby, distances)
                 if agent is not self]
        self.neighbors = [agent for agent, _ in pairs]
        if pairs:
            agents = self.neighbors
            dist = np.asarray([distance for _, distance in pairs])
            difference = self.space.calculate_difference_vector(self.position, agents=agents)
            cohesion = difference.sum(axis=0) * self.cohere_factor
            repulsion = -difference[dist < self.separation].sum(axis=0) * self.separate_factor
            alignment = np.asarray([a.direction for a in agents]).sum(axis=0) * self.match_factor
            updated = self.direction + (cohesion + repulsion + alignment) / len(agents)
            norm = np.linalg.norm(updated)
            if norm > 1e-12:
                self.direction = updated / norm
        self.position += self.direction * self.speed
