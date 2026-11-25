from mesa import Model
from mesa.datacollection import DataCollector
from mesa.discrete_space import OrthogonalMooreGrid
from mesa.experimental.scenarios import Scenario

#from mesa.examples.basic.schelling.agents import SchellingAgent # why not from agents import SchellingAgent?
try:
	# When imported as part of the `schelling` package (e.g., from a notebook).
	from .agents import SchellingAgent
except ImportError:
	# When executed directly: `python schelling/MV_python_integrator_schelling.py`
	from agents import SchellingAgent


import numpy as np

class SchellingScenario(Scenario):
    """Scenario for the Schelling model.

    Args:
        width: Width of the grid
        height: Height of the grid
        density: Initial chance for a cell to be populated (0-1)
        minority_pc: Chance for an agent to be in minority class (0-1)
        homophily: Minimum number of similar neighbors needed for happiness
        radius: Search radius for checking neighbor similarity
        rng: Seed for reproducibility
    """

    height: int = 20
    width: int = 20
    density: float = 0.8
    minority_pc: float = 0.2 #0.5
    homophily: float = 0.7 #0.2 #0.4
    radius: int = 1

    #width=20, height=20, density=0.8, minority_pc=0.2, homophily=3


class Schelling(Model):
    """Model class for the Schelling segregation model."""

    def __init__(self, scenario=None, seed=None, agentic=False):
        """Create a new Schelling model.

        Args:
            scenario: SchellingScenario containing model parameters.
            random_seed: Seed for reproducibility.
            agentic: Whether to use agentic behavior (not implemented in this example)
        """

        #begin removed
        #if scenario is None:
        #    scenario = BoidsScenario()
        #super().__init__(SchellingScenario=scenario)
        #end removed

        #begin added
        import random
        random.seed(seed)
        np.random.seed(seed)
        rng= np.random.default_rng()
        if scenario is None:
            scenario = SchellingScenario()
        scenario.rng = rng
        super().__init__(scenario=scenario,rng=rng)    
        self.random.seed(seed)
        #end added

        # Model parameters
        self.density = scenario.density
        self.minority_pc = scenario.minority_pc

        # Initialize grid
        self.grid = OrthogonalMooreGrid(
            (scenario.width, scenario.height), random=self.random, capacity=1
        )

        # Track happiness
        self.happy = 0

        # Set up data collection
        self.datacollector = DataCollector(
            model_reporters={
                "happy": "happy",
                "pct_happy": lambda m: (m.happy / len(m.agents)) * 100
                if len(m.agents) > 0
                else 0,
                "population": lambda m: len(m.agents),
                "minority_pct": lambda m: (
                    sum(1 for agent in m.agents if agent.type == 1)
                    / len(m.agents)
                    * 100
                    if len(m.agents) > 0
                    else 0
                ),
            },
            agent_reporters={"agent_type": "type"},
        )

        # Create agents and place them on the grid
        for cell in self.grid.all_cells:
            if self.random.random() < self.density:
                agent_type = 1 if self.random.random() < scenario.minority_pc else 0
                SchellingAgent(
                    self,
                    cell,
                    agent_type,
                    homophily=scenario.homophily,
                    radius=scenario.radius,
                )

        # Collect initial state
        self.agents.do("assign_state")
        self.datacollector.collect(self)

    def step(self):
        """Run one step of the model."""
        self.happy = 0  # Reset counter of happy agents
        self.agents.shuffle_do("step")  # Activate all agents in random order
        self.agents.do("assign_state")
        self.datacollector.collect(self)  # Collect data
        self.running = self.happy < len(self.agents)  # Continue until everyone is happy
