from mesa.discrete_space import CellAgent


class Agent(CellAgent):
    def __init__(self, model, cell, agent_type: int) -> None:
        super().__init__(model)
        self.cell = cell
        self.type = agent_type
        self.happy = False

    def assign_state(self) -> None:
        raise NotImplementedError

    def step(self) -> None:
        raise NotImplementedError
