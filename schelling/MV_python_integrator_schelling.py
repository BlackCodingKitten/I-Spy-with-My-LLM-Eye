# -*- coding: utf-8 -*-

# The following libraries shall be installed
# python3 -m pip install numpy
# python3 -m pip install matplotlib
# python3 -m pip install py4j

import sys
import os
import json

from pathlib import Path
from uuid import uuid4
from py4j.java_gateway import JavaGateway, GatewayParameters, CallbackServerParameters

try:
    # When imported as part of the `schelling` package (e.g., from a notebook).
    from .model import Schelling, SchellingScenario
except ImportError:
    # When executed directly: `python schelling/MV_python_integrator_schelling.py`
    from model import Schelling, SchellingScenario


# Also support direct invocation by the Java bridge.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from spy.mv_support import configuration, optional_number
from spy.activation import capture_activation_order


class Model_container:

    # If the model requires parameters, add them to the constructor of the model container,
    # and store them so to be used in setSimulatorForNewSimulation.
    def __init__(self, agentic=False):
        self.agentic = agentic
        self.agent_cls, self.log_dir, self.overrides = configuration('schelling')

    # Add parameters if necessary for constructor of model
    def setSimulatorForNewSimulation(self, random_seed):
        self.innermodel = Schelling(scenario=SchellingScenario(**self.overrides), seed=int(random_seed), agent_cls=self.agent_cls)
        self.activation_order = []
        self.seed = int(random_seed)
        self.simulation_id = uuid4().hex
        self.log_path = self.log_dir / f"simulation_{self.simulation_id}.jsonl"
        self.previous_positions = {}
        self.initial_types = {int(a.unique_id): a.type for a in self.innermodel.agents}
        self.log_state()

    def performOneStepOfSimulation(self):
        with capture_activation_order(self.innermodel) as order:
            self.innermodel.step()
        self.activation_order = order
        self.log_state()

    def log_state(self):
        m = self.innermodel
        agents = []
        positions = {}
        violations = 0
        width, height = m.grid.dimensions
        for agent in sorted(m.agents, key=lambda a: a.unique_id):
            aid = int(agent.unique_id)
            raw = tuple(agent.cell.coordinate)
            if len(raw) != 2 or not (0 <= raw[0] < width and 0 <= raw[1] < height) or any(v != int(v) for v in raw):
                violations += 1
            if aid not in self.initial_types or agent.type != self.initial_types[aid]:
                violations += 1
            position = [int(v) for v in raw]
            previous = self.previous_positions.get(aid)
            positions[aid] = position
            agents.append({
                "id": aid,
                "type": int(agent.type),
                "position": position,
                "previous_position": previous,
                "happy": bool(agent.happy),
                "moved": previous is not None and previous != position,
            })
        population = len(agents)
        violations += len(positions) - len(set(map(tuple, positions.values())))
        violations += int(set(positions) != set(self.initial_types))
        happy = int(m.happy)
        if m.happy != sum(a['happy'] for a in agents):
            raise ValueError('model.happy counter disagrees with observed agent states')
        if not population:
            raise ValueError('Empty population: avgHappy undefined')
        first = next(iter(m.agents), None)
        record = {
            "simulation_id": self.simulation_id,
            "seed": self.seed,
            "step": int(m.steps),
            "population": population,
            "activation_order": self.activation_order,
            "invariant_violation_count": violations,
            "implementation": "native" if self.agent_cls is None else "inferred",
            "log_protocol": "traced_seeded_v2",
            "happy": happy,
            "unhappy": population - happy,
            "avgHappy": happy / population,
            "observables": {"avgHappy": happy / population},
            "running": bool(m.running),
            "parameters": {
                "density": float(m.density),
                "minority_pc": float(m.minority_pc),
                "grid_dimensions": [int(v) for v in m.grid.dimensions],
                "homophily": optional_number(first, "homophily"),
                "radius": optional_number(first, "radius", int),
            },
            "agents": agents,
        }
        with self.log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
        self.previous_positions = positions

    def getTime(self):
        return float(self.innermodel.steps)

    def rval(self, obs):
        if obs == 'avgHappy_Noise':
            avg = float(self.innermodel.happy / len(self.innermodel.agents))
            avg = avg + self.innermodel.random.normalvariate(0, 0.5)
            return avg
        elif obs == 'avgHappy':
            avg = float(self.innermodel.happy / len(self.innermodel.agents))
            return avg
        else:
            return 0.0


class SimulationWrapper(object):

    # constructor for Python
    def __init__(self, model_container):
        self.model_container = model_container

    # code to let multivesta initialize the simulator for a new simulation
    # that is, re-initialize the model to its initial state, and set the
    # new random seed
    def setSimulatorForNewSimulation(self, random_seed):
        self.model_container.setSimulatorForNewSimulation(random_seed)

    # code to let multivesta ask the simulator to perform a step of simulation
    def performOneStepOfSimulation(self):
        self.model_container.performOneStepOfSimulation()

    def performWholeSimulation(self):
        print('Not supported\n')

    # code to let multivesta ask the simulator the current simulated time
    def getTime(self):
        return float(self.model_container.getTime())

    # code to let multivesta ask the simulator to return the value of the
    # specified observation in the current state of the simulation
    def rval(self, obs):
        return float(self.model_container.rval(obs))

    class Java:
        implements = ['vesta.python.IPythonSimulatorWrapper']


if __name__ == '__main__':
    porta = int(sys.argv[1])
    callback_porta = int(sys.argv[2])
    print(
        'Python engine: expecting connection with java on port: '
        + str(porta)
        + ' and callback connection on port '
        + str(callback_porta)
    )
    gateway = JavaGateway(
        start_callback_server=True,
        gateway_parameters=GatewayParameters(port=porta),
        callback_server_parameters=CallbackServerParameters(port=callback_porta),
    )

    model_container = Model_container()
    gateway.entry_point.playWithState(SimulationWrapper(model_container))
