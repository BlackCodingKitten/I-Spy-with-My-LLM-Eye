# -*- coding: utf-8 -*-

#The following libraries shall be installed 
# #pip install numpy
# #pip install matplotlib
# #pip install py4j
# #pip install networkx
# #pip install mesa

import sys
import json
import os
from pathlib import Path
from uuid import uuid4
from py4j.java_gateway import JavaGateway, GatewayParameters, CallbackServerParameters
import numpy as np

try:
	# When imported as part of the `schelling` package (e.g., from a notebook).
	from .model import BoidFlockers
except ImportError:
	# When executed directly: `python schelling/MV_python_integrator_schelling.py`
	from model import BoidFlockers

class Model_container:

	#
	#If the model requires parameters, add them to the constructor of the model container, and store them so to be used in setSimulatorForNewSimulation.
	#def __init__(self, ):
	#	

	# Add parameters if necessary for constructor of model
	def setSimulatorForNewSimulation(self, random_seed):
	    self.innermodel = BoidFlockers(seed=random_seed)
	    self.seed = int(random_seed)
	    self.simulation_id = uuid4().hex
	    directory = Path(os.environ.get("BOIDS_LOG_DIR", str(Path(__file__).resolve().parent / "boids_logs")))
	    directory.mkdir(parents=True, exist_ok=True)
	    self.log_path = directory / f"simulation_{self.simulation_id}.jsonl"
	    self.previous = {}
	    self.log_state()

	def performOneStepOfSimulation(self):
	    self.innermodel.step()
	    self.log_state()

	def log_state(self):
	    model = self.innermodel
	    agents = []
	    current = {}
	    for agent in sorted(model.agents, key=lambda a: a.unique_id):
	        aid = int(agent.unique_id)
	        position = np.asarray(agent.position).tolist()
	        previous = self.previous.get(aid)
	        current[aid] = position
	        agents.append({
	            "id": aid,
	            "position": position,
	            "previous_position": previous,
	            "direction": np.asarray(agent.direction).tolist(),
	            "moved": previous is not None and previous != position,
	            "speed": float(agent.speed),
	            "vision": float(agent.vision),
	            "separation": float(agent.separation),
	            "cohere_factor": float(agent.cohere_factor),
	            "separate_factor": float(agent.separate_factor),
	            "match_factor": float(agent.match_factor),
	            "neighbor_ids_at_activation": [int(n.unique_id) for n in agent.neighbors],
	        })
	    record = {
	        "simulation_id": self.simulation_id,
	        "seed": self.seed,
	        "step": int(model.steps),
	        "population": len(agents),
	        "running": bool(model.running),
	        "space_dimensions": np.asarray(model.space.size).tolist(),
	        "torus": bool(model.space.torus),
	        "agents": agents,
	    }
	    with self.log_path.open("a", encoding="utf-8") as stream:
	        stream.write(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")
	    self.previous = current

	def getTime(self):
		return float(self.innermodel.steps)

	def rval(self, obs):
		"""
		Evaluate observations on simulation states
		"""
		if obs == 'avg_distance_from_centroid':
			#https://vergenet.net/~conrad/boids/pseudocode.html
			#Rule 1: Boids try to fly towards the centre of mass of neighbouring boids.
			cumul_distance=0
			for current_agent in self.innermodel.agents:
				if len(current_agent.neighbors) > 0:
					sum_pos_neigh=np.zeros(2)    
					for neighbor in current_agent.neighbors:
						sum_pos_neigh += neighbor.pos
					centroid = sum_pos_neigh / float(len(current_agent.neighbors))
					distances, _ = self.innermodel.space.calculate_distances(centroid,[current_agent])
					cumul_distance+=distances[0]
					#cumul_distance+=self.innermodel.space.get_distance(current_agent.pos, centroid)
			return cumul_distance/float(len(self.innermodel.agents))
		
		elif obs == 'avg_visible_neighbours':
			total_neighbours = 0
			for current_agent in self.innermodel.agents:
				neighbors = current_agent.neighbors
				#neighbors = self.space.get_neighbors(current_agent.pos, current_agent.vision, False)
				total_neighbours += len(neighbors)
			return total_neighbours / float(len(self.innermodel.agents))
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
	print('Python engine: expecting connection with java on port: '+str(porta)+' and callback connection on port '+str(callback_porta))
	gateway = JavaGateway(start_callback_server=True,gateway_parameters=GatewayParameters(port=porta),callback_server_parameters=CallbackServerParameters(port=callback_porta))
	

	#In old file we were using
	#model=boid_flockers_model.BoidFlockers(population=100, width=100, height=100, speed=2, cohere=0.03, match=0.05)#a
	#model=boid_flockers_model.BoidFlockers(population=100, width=100, height=100, speed=2, cohere=0.04, match=0.05)#b #cohere=0.09
	#model=boid_flockers_model.BoidFlockers(100, 100, 100, speed=5, vision=5, cohere=0.09)
	#model=boid_flockers_model.BoidFlockers(100, 100, 100, speed=5, vision=5, cohere=0.3)
	#model=boid_flockers_model.BoidFlockers(100, 100, 100, speed=5, vision=5, cohere=0.7)
	
	model_container=Model_container()
	gateway.entry_point.playWithState(SimulationWrapper(model_container))