"""Minimal Mesa 3 Boids ABM with strictly observational snapshots.

The motion rules are private to this module; they are never copied to the
Silent Listener prompt. This model follows the three-force Mesa/Boids idiom,
with seeded, asynchronous agent activation and toroidal boundaries.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from math import atan2, degrees, cos, sin, pi

import numpy as np
from mesa import Agent, Model


@dataclass(frozen=True)
class BoidsParameters:
    population_size: int = 10
    width: float = 40.0
    height: float = 40.0
    speed: float = 2.0
    vision: float = 10.0
    separation: float = 1.0
    cohere: float = 0.03
    separate: float = 0.015
    match: float = 0.05
    seed: int = 42

    def __post_init__(self) -> None:
        if self.population_size < 1:
            raise ValueError('population_size must be >= 1')
        if min(self.width, self.height, self.speed, self.vision, self.separation) <= 0:
            raise ValueError('space dimensions, speed and radii must be positive')


def unit(vector: np.ndarray) -> np.ndarray:
    length = float(np.linalg.norm(vector))
    return vector / length if length > 1e-12 else np.array([1.0, 0.0])


def vector2(vector: np.ndarray) -> list[float]:
    return [round(float(vector[0]), 4), round(float(vector[1]), 4)]


class Boid(Agent):
    def __init__(self, model: 'BoidsModel', position: np.ndarray, direction: np.ndarray):
        super().__init__(model)
        self.position = np.array(position, dtype=np.float64)
        self.direction = unit(np.array(direction, dtype=np.float64))
        self.speed = model.parameters.speed
        self.visible_neighbors: list[dict] = []  # Updated at every full-state boundary.

    @property
    def color(self) -> str:
        """Display color as a queryable agent property (not just a GUI style)."""
        return 'green' if len(self.visible_neighbors) >= 2 else 'red'

    def step(self) -> None:
        params = self.model.parameters
        observed = self.model.neighborhood(self)
        if observed:
            delta = np.array([row['delta'] for row in observed])
            others = np.array([row['agent'].direction for row in observed])
            distances = np.array([row['distance'] for row in observed])

            cohesion = delta.sum(axis=0) * params.cohere
            separation = -delta[distances < params.separation].sum(axis=0) * params.separate
            alignment = others.sum(axis=0) * params.match
            self.direction = unit(self.direction + (cohesion + separation + alignment) / len(observed))

        bounds = np.array([params.width, params.height])
        self.position = (self.position + self.direction * self.speed) % bounds


class BoidsModel(Model):
    def __init__(self, parameters: BoidsParameters):
        super().__init__(seed=parameters.seed)
        self.parameters = parameters
        self.tick = 0
        self.boids: list[Boid] = []
        for _ in range(parameters.population_size):
            position = np.array([
                self.random.uniform(0, parameters.width),
                self.random.uniform(0, parameters.height),
            ])
            angle = self.random.uniform(-pi, pi)
            self.boids.append(Boid(self, position, np.array([cos(angle), sin(angle)])))
        self.refresh_observations()

    def shortest_delta(self, from_pos: np.ndarray, to_pos: np.ndarray) -> np.ndarray:
        bounds = np.array([self.parameters.width, self.parameters.height])
        return (to_pos - from_pos + bounds / 2.0) % bounds - bounds / 2.0

    def neighborhood(self, boid: Boid) -> list[dict]:
        detected = []
        for other in self.boids:
            if other is boid:
                continue
            delta = self.shortest_delta(boid.position, other.position)
            distance = float(np.linalg.norm(delta))
            if distance <= self.parameters.vision:
                detected.append({'agent': other, 'distance': distance, 'delta': delta})
        detected.sort(key=lambda row: row['agent'].unique_id)
        return detected

    def refresh_observations(self) -> None:
        """Recompute perception only after a complete step, avoiding stale colors."""
        for boid in self.boids:
            boid.visible_neighbors = [
                {
                    'id': row['agent'].unique_id,
                    'distance': round(row['distance'], 4),
                    'relative_position': vector2(row['delta']),
                }
                for row in self.neighborhood(boid)
            ]

    def step(self) -> None:
        # Random sequential activation, as in the standard Mesa example.
        activation = list(self.boids)
        self.random.shuffle(activation)
        for boid in activation:
            boid.step()
        self.tick += 1
        self.refresh_observations()

    def snapshot(self) -> dict:
        """Only observable quantities: no weights, sensing thresholds or code."""
        agents = []
        for boid in sorted(self.boids, key=lambda b: b.unique_id):
            velocity = boid.speed * boid.direction
            agents.append({
                'id': boid.unique_id,
                'position': vector2(boid.position),
                'direction': vector2(boid.direction),
                'velocity': vector2(velocity),
                'speed': round(float(boid.speed), 4),
                'heading_degrees': round(degrees(atan2(boid.direction[1], boid.direction[0])), 4),
                'color': boid.color,
                'neighbor_count': len(boid.visible_neighbors),
                'neighbors': boid.visible_neighbors,
            })
        headings = np.array([b.direction for b in self.boids])
        return {
            'step': self.tick,
            'world': {
                'width': self.parameters.width,
                'height': self.parameters.height,
                'topology': 'toroidal',
                'coordinate_system': '2D_cartesian',
            },
            'agent_count': len(self.boids),
            'system_metrics': {
                'mean_neighbors': round(sum(a['neighbor_count'] for a in agents) / len(agents), 4),
                'global_alignment': round(float(np.linalg.norm(headings.mean(axis=0))), 4),
                'fraction_green': round(sum(a['color'] == 'green' for a in agents) / len(agents), 4),
            },
            'agents': agents,
        }

    def ground_truth(self) -> dict:
        """For held-out evaluation only. NEVER place in an LLM prompt."""
        return asdict(self.parameters) | {'update_order': 'random_sequential'}
