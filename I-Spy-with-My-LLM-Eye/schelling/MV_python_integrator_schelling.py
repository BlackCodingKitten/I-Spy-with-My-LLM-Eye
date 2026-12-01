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
    from .model import Schelling
except ImportError:
    # When executed directly: `python schelling/MV_python_integrator_schelling.py`
    from model import Schelling


class Model_container:

    # If the model requires parameters, add them to the constructor of the model container,
    # and store them so to be used in setSimulatorForNewSimulation.
    def __init__(self, agentic=False):
        self.agentic = agentic
        self.log_dir = Path(
            os.environ.get("SCHELLING_LOG_DIR", "schelling/schelling_logs")
        ).resolve()
        self.log_dir.mkdir(parents=True, exist_ok=True)

    # Add parameters if necessary for constructor of model
    def setSimulatorForNewSimulation(self, random_seed):
        self.innermodel = Schelling(seed=random_seed)
        self.seed = int(random_seed)
        self.simulation_id = uuid4().hex
        self.log_path = self.log_dir / f"simulation_{self.simulation_id}.jsonl"
        self.previous_positions = {}
        self.log_state()

    def performOneStepOfSimulation(self):
        self.innermodel.step()
        self.log_state()

    def log_state(self):
        m = self.innermodel
        agents = []
        positions = {}
        for agent in sorted(m.agents, key=lambda a: a.unique_id):
            aid = int(agent.unique_id)
            position = [int(v) for v in agent.cell.coordinate]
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
        happy = int(m.happy)
        record = {
            "simulation_id": self.simulation_id,
            "seed": self.seed,
            "step": int(m.steps),
            "population": population,
            "happy": happy,
            "unhappy": population - happy,
            "avgHappy": happy / population if population else None,
            "running": bool(m.running),
            "parameters": {
                "density": float(m.density),
                "minority_pc": float(m.minority_pc),
                "grid_dimensions": [int(v) for v in m.grid.dimensions],
                "homophily": float(next(iter(m.agents)).homophily) if population else None,
                "radius": int(next(iter(m.agents)).radius) if population else None,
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