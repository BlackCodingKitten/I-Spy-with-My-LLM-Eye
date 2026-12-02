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
    
    Assumed state attributes (required for rule implementation):
    - self.target_cell: Cell representing the agent's target position.
      Initialized by model or configuration based on agent type/ID.
    """

    def __init__(self, model, cell, agent_type: int) -> None:
        super().__init__(model)
        self.cell = cell
        self.type = agent_type
        self.happy = False
        # Target position must be set by model/configuration before first step
        # Assumption: target_cell is pre-configured based on agent type or ID
        self.target_cell = None

    def assign_state(self) -> None:
        """Update agent state including happy status.
        
        Increments self.model.happy counter if self.happy is True.
        Based on R002: happy state correlates with reaching target.
        """
        if self.happy:
            self.model.happy += 1

    def step(self) -> None:
        """Move agent towards target position.
        
        Implements R001: Move one cell closer to target_cell each step.
        Implements R002: Set happy=True when reaching target.
        """
        # Check if target is configured
        if self.target_cell is None:
            return
        
        # Check if already at target
        if self.cell == self.target_cell:
            self.happy = True
            return
        
        # Calculate direction vector components
        dx = 0
        dy = 0
        
        if self.cell.x < self.target_cell.x:
            dx = 1
        elif self.cell.x > self.target_cell.x:
            dx = -1
        
        if self.cell.y < self.target_cell.y:
            dy = 1
        elif self.cell.y > self.target_cell.y:
            dy = -1
        
        # Move to adjacent cell in direction of target
        # Using grid move interface per simulation contract
        new_cell = self.cell.move(dx, dy)
        self.cell = new_cell
        
        # Update happy state after movement
        if self.cell == self.target_cell:
            self.happy = True