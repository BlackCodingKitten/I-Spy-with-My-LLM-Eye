from mesa.discrete_space import CellAgent


class Agent(CellAgent):
    """Discrete-grid agent interface contract.

    Required state attributes:
    - self.cell: Mesa grid Cell currently occupied by the agent.
    - self.type: integer agent category assigned at initialization.
    - self.happy: boolean state updated in assign_state().

    Available Mesa interfaces (operations, not prescribed behavior):
    - self.cell.coordinate: integer coordinate pair; read-only for movement.
    - self.cell.get_neighborhood(radius=r).agents: iterable agents in the
      grid neighborhood defined by the supplied radius.
    - self.model.grid.select_random_empty_cell(): selects a random free cell.
    - Assign self.cell to a valid Cell to relocate the agent; do not mutate
      coordinates. self.model.grid.all_cells exposes the grid cells.
    - self.random and self.model.rng are the environment's seeded RNGs.
    - The environment activates step() sequentially in shuffled order and
      calls assign_state() on all agents after initialization and after steps.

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
