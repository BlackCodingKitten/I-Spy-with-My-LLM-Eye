"""Schelling agent on a single-occupancy Mesa Moore grid."""

from mesa.discrete_space import CellAgent


class SchellingAgent(CellAgent):
    def __init__(self, model, cell, agent_type: int, homophily: float, radius: int):
        super().__init__(model)
        self.cell = cell
        self.type = int(agent_type)
        self.homophily = float(homophily)
        self.radius = int(radius)
        self.happy = False

    def update_happiness(self):
        neighbors = [agent for agent in self.cell.get_neighborhood(radius=self.radius).agents
                     if agent is not self]
        same = sum(agent.type == self.type for agent in neighbors)
        similarity = same / len(neighbors) if neighbors else 0.0
        self.happy = similarity >= self.homophily
        return self.happy

    def step(self):
        if not self.happy:
            self.cell = self.model.grid.select_random_empty_cell()
            self.model.moves_last_step += 1
