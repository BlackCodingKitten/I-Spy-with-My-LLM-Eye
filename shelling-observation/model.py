"""Schelling segregation in Mesa 3.5.2. No dependency on the observer."""

from __future__ import annotations

from mesa import Model
from mesa.datacollection import DataCollector
from mesa.discrete_space import OrthogonalMooreGrid
from mesa.experimental.scenarios import Scenario

from agents import SchellingAgent


class SchellingScenario(Scenario):
    width: int = 8
    height: int = 8
    density: float = 0.5
    minority_pc: float = 0.5
    homophily: float = 0.4
    radius: int = 1


class Schelling(Model):
    def __init__(self, scenario=None):
        scenario = scenario if scenario is not None else SchellingScenario()
        if scenario.width < 2 or scenario.height < 2:
            raise ValueError('The grid must be at least 2 x 2')
        if not (0 < scenario.density < 1):
            raise ValueError('density must satisfy 0 < density < 1')
        if not (0 <= scenario.minority_pc <= 1 and 0 <= scenario.homophily <= 1):
            raise ValueError('minority_pc and homophily must be within [0, 1]')
        if scenario.radius < 1:
            raise ValueError('radius must be >= 1')
        super().__init__(scenario=scenario)
        self.width = int(scenario.width)
        self.height = int(scenario.height)
        self.grid = OrthogonalMooreGrid(
            (self.width, self.height), random=self.random, capacity=1,
            torus=False,
        )
        # Fixed initial population improves comparability between random seeds.
        # Reserve at least one empty cell for relocation; occupancy is approximately density.
        cells = list(self.grid.all_cells)
        self.random.shuffle(cells)
        population = min(len(cells) - 1, max(1, round(len(cells) * scenario.density)))
        for cell in cells[:population]:
            group = int(self.random.random() < scenario.minority_pc)
            SchellingAgent(self, cell, group, scenario.homophily, scenario.radius)
        self.moves_last_step = 0
        self.total_moves = 0
        self.happy = 0
        self._update_states()
        self.running = self.happy != len(self.agents)
        self.datacollector = DataCollector(model_reporters={
            'ratio_happy': lambda m: m.eval('ratio_happy'),
            'happy': 'happy',
            'moves_last_step': 'moves_last_step',
        })
        self.datacollector.collect(self)

    def _update_states(self):
        self.happy = sum(int(a.update_happiness()) for a in self.agents)

    def step(self):
        if not self.running:
            return
        self.moves_last_step = 0
        self.agents.shuffle_do('step')
        self.total_moves += self.moves_last_step
        self._update_states()
        self.running = self.happy != len(self.agents)
        self.datacollector.collect(self)

    def observe(self) -> dict:
        """Externally visible position and anonymous group; no happy/threshold data."""
        return {
            'step': self.steps,
            'agents': [
                {'id': int(a.unique_id), 'x': int(a.cell.coordinate[0]),
                 'y': int(a.cell.coordinate[1]), 'type': 'A' if a.type == 0 else 'B'}
                for a in sorted(self.agents, key=lambda a: a.unique_id)
            ],
        }

    def eval(self, observable: str) -> float:
        if observable == 'step':
            return float(self.steps)
        if observable == 'population':
            return float(len(self.agents))
        if observable == 'ratio_happy':
            return self.happy / len(self.agents) if len(self.agents) else 1.0
        if observable == 'moves_last_step':
            return float(self.moves_last_step)
        if observable == 'total_moves':
            return float(self.total_moves)
        if observable == 'minority_fraction':
            return (sum(a.type == 1 for a in self.agents) / len(self.agents)
                    if len(self.agents) else 0.0)
        if observable == 'converged':
            return float(not self.running)
        raise KeyError(f'Unknown observable: {observable!r}')
