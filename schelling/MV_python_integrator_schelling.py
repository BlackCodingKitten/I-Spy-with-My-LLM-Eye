# -*- coding: utf-8 -*-

#The following libraries shall be installed 
#python3 -m pip install numpy
#python3 -m pip install matplotlib
#python3 -m pip install py4j

import sys
from py4j.java_gateway import JavaGateway, GatewayParameters, CallbackServerParameters

try:
	# When imported as part of the `schelling` package (e.g., from a notebook).
	from .model import Schelling
except ImportError:
	# When executed directly: `python schelling/MV_python_integrator_schelling.py`
	from model import Schelling

class Model_container:

	#
	#If the model requires parameters, add them to the constructor of the model container, and store them so to be used in setSimulatorForNewSimulation.
	def __init__(self, agentic=False):
		self.agentic=agentic
		

	# Add parameters if necessary for constructor of model
	def setSimulatorForNewSimulation(self, random_seed):
		self.innermodel=Schelling(seed=random_seed)	

	def performOneStepOfSimulation(self):
		self.innermodel.step()

	def getTime(self):
		return float(self.innermodel.steps)
	
	def rval(self, obs):
		if obs == 'avgHappy_Noise':
			avg=float(self.innermodel.happy / len(self.innermodel.agents))
			avg=avg +self.innermodel.random.normalvariate(0,0.5)
			return avg
		elif obs == 'avgHappy':
			avg=float(self.innermodel.happy / len(self.innermodel.agents))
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
	print('Python engine: expecting connection with java on port: '+str(porta)+' and callback connection on port '+str(callback_porta))
	gateway = JavaGateway(start_callback_server=True,gateway_parameters=GatewayParameters(port=porta),callback_server_parameters=CallbackServerParameters(port=callback_porta))
	
	
	model_container=Model_container()
	gateway.entry_point.playWithState(SimulationWrapper(model_container))