"""Boids in Mesa 3.5.2, independent of GUI, LLM and MultiVeStA."""

from __future__ import annotations

import math
import numpy as np
from mesa import Model
from mesa.experimental.continuous_space import ContinuousSpace
from mesa.experimental.scenarios import Scenario

from agents import Boid


class BoidsScenario(Scenario):
    population_size: int = 20
    width: int = 100
    height: int = 100
    speed: float = 1.0
    vision: float = 12.0
    separation: float = 4.0
    cohere: float = 0.03
    separate: float = 0.015
    match: float = 0.05


class BoidFlockers(Model):
    def __init__(self, scenario=None):
        scenario = scenario if scenario is not None else BoidsScenario()
        if not (1 <= scenario.population_size <= 10_000):
            raise ValueError('population_size must be between 1 and 10000')
        if scenario.width <= 0 or scenario.height <= 0:
            raise ValueError('width and height must be positive')
        if scenario.speed <= 0 or scenario.vision <= 0 or scenario.separation < 0:
            raise ValueError('speed and vision must be positive and separation nonnegative')
        super().__init__(scenario=scenario)
        self.width = float(scenario.width)
        self.height = float(scenario.height)
        self.vision = float(scenario.vision)
        self.space = ContinuousSpace(
            [[0, self.width], [0, self.height]], torus=True,
            random=self.random, n_agents=scenario.population_size,
        )
        positions = self.rng.random((scenario.population_size, 2)) * self.space.size
        directions = self.rng.uniform(-1, 1, (scenario.population_size, 2))
        Boid.create_agents(
            self, scenario.population_size, self.space,
            position=positions, direction=directions,
            speed=scenario.speed, vision=scenario.vision,
            separation=scenario.separation,
            cohere=scenario.cohere, separate=scenario.separate, match=scenario.match,
        )
        self._update_angles()

    def _update_angles(self):
        for agent in self.agents:
            agent.angle = math.degrees(math.atan2(agent.direction[1], agent.direction[0]))

    def step(self):
        self.agents.shuffle_do('step')
        self._update_angles()

    def observe(self) -> dict:
        """LLM-safe visible data: no rule names, velocity or parameter values."""
        return {
            'step': self.steps,
            'agents': [
                {'id': int(a.unique_id), 'x': round(float(a.position[0]), 4),
                 'y': round(float(a.position[1]), 4)}
                for a in sorted(self.agents, key=lambda a: a.unique_id)
            ],
        }

    def eval(self, observable: str) -> float:
        """Numerical observables for headless experiments / future MultiVeStA bridge."""
        agents = list(self.agents)
        count = len(agents)
        if observable == 'step':
            return float(self.steps)
        if observable == 'population':
            return float(count)
        if observable == 'polarization':
            vectors = np.asarray([a.direction for a in agents], dtype=float)
            lengths = np.linalg.norm(vectors, axis=1)
            safe = vectors / np.maximum(lengths[:, None], 1e-12)
            return float(np.linalg.norm(safe.mean(axis=0))) if count else 0.0
        if observable in {'mean_visible_neighbors', 'mean_nearest_distance'}:
            if count < 2:
                return 0.0
            pts = np.asarray([a.position for a in agents])
            diff = np.abs(pts[:, None, :] - pts[None, :, :])
            bounds = np.array([self.width, self.height])
            diff = np.minimum(diff, bounds - diff)
            distances = np.linalg.norm(diff, axis=-1)
            np.fill_diagonal(distances, np.inf)
            if observable == 'mean_visible_neighbors':
                return float(np.count_nonzero(distances < self.vision) / count)
            return float(np.min(distances, axis=1).mean())
        raise KeyError(f'Unknown observable: {observable!r}')
