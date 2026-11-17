"""Headless reset/next/eval interface; ready for a future MultiVeStA connector.

This is a Python-side adapter, NOT MultiVeStA's Java integration itself.
"""

from model import Schelling, SchellingScenario


class SimulationAdapter:
    def __init__(self, **parameters):
        self.parameters = dict(parameters)
        self.model = None

    def reset(self, seed: int = 42):
        self.model = Schelling(scenario=SchellingScenario(rng=int(seed), **self.parameters))
        return self.state()

    def next(self):
        if self.model is None:
            raise RuntimeError('Call reset(seed) first')
        if self.model.running:
            self.model.step()
        return self.state()

    def eval(self, observable: str) -> float:
        if self.model is None:
            raise RuntimeError('Call reset(seed) first')
        return self.model.eval(observable)

    def state(self) -> dict:
        if self.model is None:
            raise RuntimeError('Call reset(seed) first')
        return self.model.observe()
