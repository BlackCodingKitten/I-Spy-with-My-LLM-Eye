from mesa.discrete_space import CellAgent


class Agent(CellAgent):
    """Discrete-grid agent interface contract.

    Required state attributes:
    - self.cell: Mesa grid Cell currently occupied by the agent.
    - self.type: integer agent category assigned at initialization.
    - self.happy: boolean state updated in assign_state().

    External synchronization contract:
    - self.model.happy: reset to 0 by the model before calling assign_state();
      increment by 1 inside assign_state() if and only if self.happy is True.
    """

    def __init__(self, model, cell, agent_type: int) -> None:
        super().__init__(model)
        self.cell = cell
        self.type = agent_type
        self.happy = False

    def assign_state(self) -> None:
        raise NotImplementedError

    def step(self) -> None:
        raise NotImplementedError