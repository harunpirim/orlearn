"""
Transportation Problem
======================

This module implements the Transportation Problem with various solution methods
and educational step-by-step explanations.

Key Concepts
------------
- Balanced Problem: Total supply equals total demand
- Unbalanced Problem: Add dummy row/column to balance
- Basic Feasible Solution: m + n - 1 basic variables
- Degeneracy: When BFS has fewer than m + n - 1 positive allocations
"""

import numpy as np
from typing import Optional
from dataclasses import dataclass
import plotly.graph_objects as go
from plotly.subplots import make_subplots

try:
    import pulp
except ImportError:
    pulp = None

from orlearn.core.base import ORProblem, Solution
from orlearn.core.utils import check_balanced


@dataclass
class TPResult:
    """Result of transportation problem solution."""
    allocation: np.ndarray
    total_cost: float
    method: str
    is_optimal: bool
    iterations: list


class TransportationProblem(ORProblem):
    """
    Transportation Problem solver with educational visualizations.
    
    The transportation problem finds the minimum cost way to ship goods
    from sources (with limited supply) to destinations (with required demand).
    
    Parameters
    ----------
    supply : list
        Supply available at each source
    demand : list
        Demand required at each destination
    costs : list of lists
        Cost matrix [source][destination]
    source_names : list, optional
        Names for sources
    dest_names : list, optional
        Names for destinations
    verbose : bool
        Print step-by-step progress
    
    Attributes
    ----------
    m : int
        Number of sources
    n : int
        Number of destinations
    is_balanced : bool
        Whether supply equals demand
    
    Example
    -------
    >>> supply = [300, 400, 500]
    >>> demand = [250, 350, 400, 200]
    >>> costs = [
    ...     [3, 1, 7, 4],
    ...     [2, 6, 5, 9],
    ...     [8, 3, 3, 2]
    ... ]
    >>> 
    >>> tp = TransportationProblem(supply, demand, costs)
    >>> 
    >>> # Get initial solution using different methods
    >>> tp.northwest_corner()  # Simple method
    >>> tp.minimum_cost()      # Better initial solution
    >>> tp.vogel()             # Usually best initial solution
    >>> 
    >>> # Find optimal solution
    >>> result = tp.solve()
    >>> print(f"Minimum Cost: ${result.total_cost}")
    >>> tp.print_solution()
    """
    
    def __init__(
        self,
        supply: list,
        demand: list,
        costs: list,
        source_names: Optional[list] = None,
        dest_names: Optional[list] = None,
        name: str = "Transportation Problem",
        verbose: bool = False
    ):
        super().__init__(name=name, verbose=verbose)
        
        self.original_supply = list(supply)
        self.original_demand = list(demand)
        self.original_costs = [list(row) for row in costs]
        
        # Check balance and add dummy if needed
        self.is_balanced, diff = check_balanced(supply, demand)
        
        if not self.is_balanced:
            self._log(f"Problem is unbalanced (difference: {diff})")
            supply, demand, costs = self._balance(supply, demand, costs, diff)
            self._log("Added dummy source/destination to balance")
        
        self.supply = np.array(supply, dtype=float)
        self.demand = np.array(demand, dtype=float)
        self.costs = np.array(costs, dtype=float)
        
        self.m = len(self.supply)  # Number of sources
        self.n = len(self.demand)  # Number of destinations
        
        self.source_names = source_names or [f"S{i+1}" for i in range(self.m)]
        self.dest_names = dest_names or [f"D{j+1}" for j in range(self.n)]
        
        # Current allocation
        self.allocation = np.zeros((self.m, self.n))
        self._result: Optional[TPResult] = None
    
    def _balance(
        self, 
        supply: list, 
        demand: list, 
        costs: list, 
        diff: float
    ) -> tuple:
        """Balance the problem by adding dummy row or column."""
        supply = list(supply)
        demand = list(demand)
        costs = [list(row) for row in costs]
        
        if diff > 0:
            # Supply > Demand: add dummy destination
            demand.append(diff)
            for row in costs:
                row.append(0)  # Zero cost to dummy
        else:
            # Demand > Supply: add dummy source
            supply.append(-diff)
            costs.append([0] * len(demand))  # Zero cost from dummy
        
        return supply, demand, costs
    
    def northwest_corner(self) -> np.ndarray:
        """
        Find initial feasible solution using Northwest Corner method.
        
        The Northwest Corner method starts at the top-left (northwest)
        corner and allocates as much as possible, then moves right or down.
        
        Returns
        -------
        np.ndarray
            Initial allocation matrix
        """
        self._log(f"\n{'='*60}")
        self._log("Northwest Corner Method")
        self._log(f"{'='*60}")
        
        allocation = np.zeros((self.m, self.n))
        supply = self.supply.copy()
        demand = self.demand.copy()
        
        i, j = 0, 0
        iteration = 0
        
        while i < self.m and j < self.n:
            iteration += 1
            
            # Allocate minimum of remaining supply and demand
            alloc = min(supply[i], demand[j])
            allocation[i, j] = alloc
            
            self._log(f"\nStep {iteration}: Allocate {alloc} to ({self.source_names[i]}, {self.dest_names[j]})")
            
            supply[i] -= alloc
            demand[j] -= alloc
            
            # Move to next cell
            if supply[i] == 0:
                i += 1
            if demand[j] == 0:
                j += 1
        
        self.allocation = allocation
        total_cost = np.sum(allocation * self.costs)
        self._log(f"\nInitial Solution Cost: {total_cost}")
        
        return allocation
    
    def minimum_cost(self) -> np.ndarray:
        """
        Find initial feasible solution using Minimum Cost method.
        
        This method allocates to the cell with minimum cost first,
        then the next minimum, and so on.
        
        Returns
        -------
        np.ndarray
            Initial allocation matrix
        """
        self._log(f"\n{'='*60}")
        self._log("Minimum Cost Method")
        self._log(f"{'='*60}")
        
        allocation = np.zeros((self.m, self.n))
        supply = self.supply.copy()
        demand = self.demand.copy()
        
        # Create list of all cells with costs
        cells = []
        for i in range(self.m):
            for j in range(self.n):
                cells.append((self.costs[i, j], i, j))
        
        # Sort by cost
        cells.sort()
        
        iteration = 0
        for cost, i, j in cells:
            if supply[i] > 0 and demand[j] > 0:
                iteration += 1
                alloc = min(supply[i], demand[j])
                allocation[i, j] = alloc
                
                self._log(f"\nStep {iteration}: Allocate {alloc} to "
                         f"({self.source_names[i]}, {self.dest_names[j]}) "
                         f"at cost {cost}")
                
                supply[i] -= alloc
                demand[j] -= alloc
        
        self.allocation = allocation
        total_cost = np.sum(allocation * self.costs)
        self._log(f"\nInitial Solution Cost: {total_cost}")
        
        return allocation
    
    def vogel(self) -> np.ndarray:
        """
        Find initial feasible solution using Vogel's Approximation Method (VAM).
        
        VAM computes penalty costs (difference between two smallest costs)
        for each row and column, then allocates to the row/column with
        highest penalty.
        
        Returns
        -------
        np.ndarray
            Initial allocation matrix
        """
        self._log(f"\n{'='*60}")
        self._log("Vogel's Approximation Method (VAM)")
        self._log(f"{'='*60}")
        
        allocation = np.zeros((self.m, self.n))
        supply = self.supply.copy()
        demand = self.demand.copy()
        costs = self.costs.copy()
        
        # Track which rows/columns are still active
        row_active = [True] * self.m
        col_active = [True] * self.n
        
        iteration = 0
        
        while sum(supply) > 1e-10 and sum(demand) > 1e-10:
            iteration += 1
            
            # Calculate penalties for rows
            row_penalties = []
            for i in range(self.m):
                if not row_active[i]:
                    row_penalties.append(-1)
                    continue
                
                active_costs = [costs[i, j] for j in range(self.n) if col_active[j]]
                if len(active_costs) >= 2:
                    sorted_costs = sorted(active_costs)
                    row_penalties.append(sorted_costs[1] - sorted_costs[0])
                elif len(active_costs) == 1:
                    row_penalties.append(active_costs[0])
                else:
                    row_penalties.append(-1)
            
            # Calculate penalties for columns
            col_penalties = []
            for j in range(self.n):
                if not col_active[j]:
                    col_penalties.append(-1)
                    continue
                
                active_costs = [costs[i, j] for i in range(self.m) if row_active[i]]
                if len(active_costs) >= 2:
                    sorted_costs = sorted(active_costs)
                    col_penalties.append(sorted_costs[1] - sorted_costs[0])
                elif len(active_costs) == 1:
                    col_penalties.append(active_costs[0])
                else:
                    col_penalties.append(-1)
            
            # Find max penalty
            max_row_penalty = max(row_penalties)
            max_col_penalty = max(col_penalties)
            
            if max_row_penalty >= max_col_penalty and max_row_penalty >= 0:
                # Select row with max penalty
                i = row_penalties.index(max_row_penalty)
                # Find minimum cost cell in this row
                min_cost = float('inf')
                best_j = -1
                for j in range(self.n):
                    if col_active[j] and costs[i, j] < min_cost:
                        min_cost = costs[i, j]
                        best_j = j
                j = best_j
            else:
                # Select column with max penalty
                j = col_penalties.index(max_col_penalty)
                # Find minimum cost cell in this column
                min_cost = float('inf')
                best_i = -1
                for i in range(self.m):
                    if row_active[i] and costs[i, j] < min_cost:
                        min_cost = costs[i, j]
                        best_i = i
                i = best_i
            
            # Allocate
            alloc = min(supply[i], demand[j])
            allocation[i, j] = alloc
            
            self._log(f"\nStep {iteration}:")
            self._log(f"  Row penalties: {row_penalties}")
            self._log(f"  Col penalties: {col_penalties}")
            self._log(f"  Allocate {alloc} to ({self.source_names[i]}, {self.dest_names[j]})")
            
            supply[i] -= alloc
            demand[j] -= alloc
            
            if supply[i] < 1e-10:
                row_active[i] = False
            if demand[j] < 1e-10:
                col_active[j] = False
        
        self.allocation = allocation
        total_cost = np.sum(allocation * self.costs)
        self._log(f"\nInitial Solution Cost: {total_cost}")
        
        return allocation
    
    def solve(self, method: str = 'optimal') -> Solution:
        """
        Find optimal solution to the transportation problem.
        
        Parameters
        ----------
        method : str
            'optimal' uses PuLP, 'northwest', 'minimum_cost', 'vogel'
            for initial solutions only
        
        Returns
        -------
        Solution
            Solution object with optimal allocation and cost
        """
        if method == 'northwest':
            self.northwest_corner()
            total_cost = np.sum(self.allocation * self.costs)
        elif method == 'minimum_cost':
            self.minimum_cost()
            total_cost = np.sum(self.allocation * self.costs)
        elif method == 'vogel':
            self.vogel()
            total_cost = np.sum(self.allocation * self.costs)
        else:
            # Use PuLP for optimal solution
            total_cost = self._solve_optimal()
        
        self._result = TPResult(
            allocation=self.allocation.copy(),
            total_cost=total_cost,
            method=method,
            is_optimal=(method == 'optimal'),
            iterations=[]
        )
        
        self.solution = Solution(
            status='optimal',
            objective_value=total_cost,
            variables={'allocation': self.allocation.tolist()},
            method=method,
        )
        self._is_solved = True
        
        return self.solution
    
    def _solve_optimal(self) -> float:
        """Solve optimally using PuLP."""
        if pulp is None:
            raise ImportError("PuLP required. Install with: pip install pulp")
        
        self._log(f"\n{'='*60}")
        self._log("Solving Optimally with PuLP")
        self._log(f"{'='*60}")
        
        # Create problem
        prob = pulp.LpProblem("Transportation", pulp.LpMinimize)
        
        # Decision variables
        x = {}
        for i in range(self.m):
            for j in range(self.n):
                x[i, j] = pulp.LpVariable(f"x_{i}_{j}", lowBound=0)
        
        # Objective: minimize cost
        prob += pulp.lpSum(
            self.costs[i, j] * x[i, j]
            for i in range(self.m)
            for j in range(self.n)
        )
        
        # Supply constraints
        for i in range(self.m):
            prob += pulp.lpSum(x[i, j] for j in range(self.n)) == self.supply[i]
        
        # Demand constraints
        for j in range(self.n):
            prob += pulp.lpSum(x[i, j] for i in range(self.m)) == self.demand[j]
        
        # Solve
        prob.solve(pulp.PULP_CBC_CMD(msg=0))
        
        # Extract solution
        for i in range(self.m):
            for j in range(self.n):
                self.allocation[i, j] = x[i, j].varValue
        
        total_cost = pulp.value(prob.objective)
        self._log(f"\nOptimal Cost: {total_cost}")
        
        return total_cost
    
    def print_solution(self) -> None:
        """Print the current solution in a formatted table."""
        print(f"\n{'Transportation Solution':^60}")
        print("=" * 60)
        
        # Header
        header = "From\\To  | " + " | ".join(f"{d:>8}" for d in self.dest_names) + " | Supply"
        print(header)
        print("-" * len(header))
        
        # Rows
        for i in range(self.m):
            row = f"{self.source_names[i]:>8} | "
            for j in range(self.n):
                alloc = self.allocation[i, j]
                if alloc > 0:
                    row += f"{alloc:>8.0f} | "
                else:
                    row += f"{'—':>8} | "
            row += f"{self.supply[i]:>6.0f}"
            print(row)
        
        print("-" * len(header))
        
        # Demand row
        demand_row = "Demand   | " + " | ".join(f"{d:>8.0f}" for d in self.demand) + " |"
        print(demand_row)
        
        # Total cost
        total_cost = np.sum(self.allocation * self.costs)
        print(f"\nTotal Transportation Cost: {total_cost:.2f}")
    
    def visualize(
        self,
        width: int = 900,
        height: int = 600
    ) -> go.Figure:
        """
        Create an interactive visualization of the transportation solution.
        
        Returns
        -------
        plotly.graph_objects.Figure
            Heatmap and flow diagram
        """
        if not self._is_solved:
            self.solve()
        
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=('Allocation Matrix', 'Transportation Network'),
            column_widths=[0.5, 0.5]
        )
        
        # Allocation heatmap
        fig.add_trace(
            go.Heatmap(
                z=self.allocation,
                x=self.dest_names,
                y=self.source_names,
                colorscale='Blues',
                showscale=True,
                colorbar=dict(title='Units', x=0.45),
                text=[[f"{self.allocation[i,j]:.0f}<br>Cost: {self.costs[i,j]}"
                       for j in range(self.n)] for i in range(self.m)],
                texttemplate="%{text}",
                hovertemplate="From: %{y}<br>To: %{x}<br>Units: %{z:.0f}<extra></extra>"
            ),
            row=1, col=1
        )
        
        # Network visualization
        # Position sources on left, destinations on right
        source_y = np.linspace(1, 0, self.m)
        dest_y = np.linspace(1, 0, self.n)
        
        # Draw flow lines
        max_flow = np.max(self.allocation)
        for i in range(self.m):
            for j in range(self.n):
                if self.allocation[i, j] > 0:
                    width_line = 1 + 5 * (self.allocation[i, j] / max_flow)
                    fig.add_trace(
                        go.Scatter(
                            x=[0, 1],
                            y=[source_y[i], dest_y[j]],
                            mode='lines',
                            line=dict(
                                color='rgba(52, 152, 219, 0.6)',
                                width=width_line
                            ),
                            hovertemplate=(
                                f"{self.source_names[i]} → {self.dest_names[j]}<br>"
                                f"Flow: {self.allocation[i,j]:.0f}<br>"
                                f"Cost: {self.costs[i,j]}<extra></extra>"
                            ),
                            showlegend=False
                        ),
                        row=1, col=2
                    )
        
        # Draw source nodes
        fig.add_trace(
            go.Scatter(
                x=[0] * self.m,
                y=source_y,
                mode='markers+text',
                marker=dict(size=30, color='#27ae60'),
                text=self.source_names,
                textposition='middle left',
                name='Sources',
                hovertemplate="%{text}<br>Supply: %{customdata}<extra></extra>",
                customdata=self.supply
            ),
            row=1, col=2
        )
        
        # Draw destination nodes
        fig.add_trace(
            go.Scatter(
                x=[1] * self.n,
                y=dest_y,
                mode='markers+text',
                marker=dict(size=30, color='#e74c3c'),
                text=self.dest_names,
                textposition='middle right',
                name='Destinations',
                hovertemplate="%{text}<br>Demand: %{customdata}<extra></extra>",
                customdata=self.demand
            ),
            row=1, col=2
        )
        
        total_cost = np.sum(self.allocation * self.costs)
        fig.update_layout(
            title=dict(
                text=f"{self.name}<br><sub>Minimum Cost: {total_cost:.2f}</sub>",
                x=0.5
            ),
            width=width,
            height=height,
            template='plotly_white'
        )
        
        fig.update_xaxes(showticklabels=False, showgrid=False, row=1, col=2)
        fig.update_yaxes(showticklabels=False, showgrid=False, row=1, col=2)
        
        return fig



