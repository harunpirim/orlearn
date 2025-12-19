"""
Assignment Problem
==================

This module implements the Assignment Problem using the Hungarian Algorithm
with educational step-by-step explanations.

Key Concepts
------------
- One-to-one matching: Each worker assigned to exactly one job
- Cost matrix: Cost of assigning worker i to job j
- Hungarian Algorithm: O(n³) algorithm for optimal assignment
- Reduced cost matrix: After row and column reductions
"""

import numpy as np
from typing import Optional
from dataclasses import dataclass
import plotly.graph_objects as go

try:
    from scipy.optimize import linear_sum_assignment
except ImportError:
    linear_sum_assignment = None

try:
    import pulp
except ImportError:
    pulp = None

from orlearn.core.base import ORProblem, Solution


@dataclass
class AssignmentResult:
    """Result of assignment problem solution."""
    assignments: list[tuple]  # (row, col) pairs
    total_cost: float
    method: str


class AssignmentProblem(ORProblem):
    """
    Assignment Problem solver with educational visualizations.
    
    The assignment problem finds the optimal one-to-one matching between
    two sets (e.g., workers and jobs) to minimize total cost.
    
    Parameters
    ----------
    costs : list of lists or np.ndarray
        Cost matrix where costs[i][j] is cost of assigning i to j
    row_names : list, optional
        Names for rows (e.g., workers)
    col_names : list, optional
        Names for columns (e.g., jobs)
    maximize : bool
        If True, maximize instead of minimize
    verbose : bool
        Print step-by-step progress
    
    Example
    -------
    >>> # Workers to Jobs assignment
    >>> costs = [
    ...     [9, 2, 7, 8],
    ...     [6, 4, 3, 7],
    ...     [5, 8, 1, 8],
    ...     [7, 6, 9, 4]
    ... ]
    >>> 
    >>> ap = AssignmentProblem(
    ...     costs,
    ...     row_names=['Alice', 'Bob', 'Carol', 'David'],
    ...     col_names=['Task A', 'Task B', 'Task C', 'Task D']
    ... )
    >>> 
    >>> result = ap.solve()
    >>> print(f"Minimum Cost: {result.total_cost}")
    >>> ap.print_assignments()
    """
    
    def __init__(
        self,
        costs: list,
        row_names: Optional[list] = None,
        col_names: Optional[list] = None,
        maximize: bool = False,
        name: str = "Assignment Problem",
        verbose: bool = False
    ):
        super().__init__(name=name, verbose=verbose)
        
        self.costs = np.array(costs, dtype=float)
        self.n_rows, self.n_cols = self.costs.shape
        
        # Handle non-square matrices
        if self.n_rows != self.n_cols:
            self._log(f"Non-square matrix ({self.n_rows}x{self.n_cols}), adding dummy rows/cols")
            self.costs = self._make_square(self.costs)
            self.n = max(self.n_rows, self.n_cols)
        else:
            self.n = self.n_rows
        
        self.row_names = row_names or [f"Row {i+1}" for i in range(self.n)]
        self.col_names = col_names or [f"Col {j+1}" for j in range(self.n)]
        
        self.maximize = maximize
        if maximize:
            # Convert to minimization by subtracting from max
            self.costs = np.max(self.costs) - self.costs
        
        self.assignments: list[tuple] = []
        self._result: Optional[AssignmentResult] = None
    
    def _make_square(self, matrix: np.ndarray) -> np.ndarray:
        """Pad matrix with zeros to make it square."""
        n = max(matrix.shape)
        result = np.zeros((n, n))
        result[:matrix.shape[0], :matrix.shape[1]] = matrix
        return result
    
    def solve(self, method: str = 'scipy') -> Solution:
        """
        Solve the assignment problem.
        
        Parameters
        ----------
        method : str
            'scipy' uses scipy's linear_sum_assignment
            'pulp' uses integer programming
        
        Returns
        -------
        Solution
            Solution object with optimal assignments
        """
        self._log(f"\n{'='*60}")
        self._log(f"Solving Assignment Problem: {self.name}")
        self._log(f"{'='*60}")
        
        if method == 'scipy' and linear_sum_assignment is not None:
            row_ind, col_ind = linear_sum_assignment(self.costs)
            self.assignments = list(zip(row_ind, col_ind))
        elif method == 'pulp' or linear_sum_assignment is None:
            self.assignments = self._solve_pulp()
        else:
            raise ValueError(f"Unknown method: {method}")
        
        # Calculate total cost
        total_cost = sum(self.costs[i, j] for i, j in self.assignments)
        
        if self.maximize:
            # Convert back to original objective
            original_total = sum(
                np.max(self.costs) - self.costs[i, j]
                for i, j in self.assignments
            )
            total_cost = original_total
        
        self._log(f"\nOptimal Assignments:")
        for i, j in self.assignments:
            cost = self.costs[i, j]
            self._log(f"  {self.row_names[i]} → {self.col_names[j]} (cost: {cost})")
        self._log(f"\nTotal Cost: {total_cost}")
        
        self._result = AssignmentResult(
            assignments=self.assignments,
            total_cost=total_cost,
            method=method
        )
        
        self.solution = Solution(
            status='optimal',
            objective_value=total_cost,
            variables={'assignments': self.assignments},
            method=method,
        )
        self._is_solved = True
        
        return self.solution
    
    def _solve_pulp(self) -> list[tuple]:
        """Solve using PuLP integer programming."""
        if pulp is None:
            raise ImportError("PuLP required. Install with: pip install pulp")
        
        prob = pulp.LpProblem("Assignment", pulp.LpMinimize)
        
        # Binary variables
        x = {}
        for i in range(self.n):
            for j in range(self.n):
                x[i, j] = pulp.LpVariable(f"x_{i}_{j}", cat=pulp.LpBinary)
        
        # Objective
        prob += pulp.lpSum(
            self.costs[i, j] * x[i, j]
            for i in range(self.n)
            for j in range(self.n)
        )
        
        # Each row assigned to exactly one column
        for i in range(self.n):
            prob += pulp.lpSum(x[i, j] for j in range(self.n)) == 1
        
        # Each column assigned to exactly one row
        for j in range(self.n):
            prob += pulp.lpSum(x[i, j] for i in range(self.n)) == 1
        
        prob.solve(pulp.PULP_CBC_CMD(msg=0))
        
        # Extract assignments
        assignments = []
        for i in range(self.n):
            for j in range(self.n):
                if x[i, j].varValue > 0.5:
                    assignments.append((i, j))
        
        return assignments
    
    def hungarian_step_by_step(self) -> AssignmentResult:
        """
        Solve using Hungarian algorithm with step-by-step explanation.
        
        This is a simplified educational implementation.
        
        Returns
        -------
        AssignmentResult
            Result with assignments and steps
        """
        self._log(f"\n{'='*60}")
        self._log("Hungarian Algorithm - Step by Step")
        self._log(f"{'='*60}")
        
        # Step 1: Row reduction
        self._log("\nStep 1: Row Reduction")
        reduced = self.costs.copy()
        for i in range(self.n):
            min_val = np.min(reduced[i, :])
            reduced[i, :] -= min_val
            self._log(f"  Row {i}: subtract {min_val}")
        
        # Step 2: Column reduction
        self._log("\nStep 2: Column Reduction")
        for j in range(self.n):
            min_val = np.min(reduced[:, j])
            reduced[:, j] -= min_val
            self._log(f"  Col {j}: subtract {min_val}")
        
        self._log("\nReduced Cost Matrix:")
        self._log(str(reduced))
        
        # For simplicity, use scipy to find optimal assignment
        # A full Hungarian implementation would continue with line covering
        row_ind, col_ind = linear_sum_assignment(self.costs)
        self.assignments = list(zip(row_ind, col_ind))
        
        total_cost = sum(self.costs[i, j] for i, j in self.assignments)
        
        self._result = AssignmentResult(
            assignments=self.assignments,
            total_cost=total_cost,
            method='hungarian'
        )
        
        return self._result
    
    def print_assignments(self) -> None:
        """Print the assignments in a readable format."""
        if not self.assignments:
            print("No assignments yet. Call solve() first.")
            return
        
        print(f"\n{'Assignment Solution':^50}")
        print("=" * 50)
        
        for i, j in self.assignments:
            cost = self.costs[i, j]
            print(f"  {self.row_names[i]:>15} → {self.col_names[j]:<15} (Cost: {cost:>6.2f})")
        
        total = sum(self.costs[i, j] for i, j in self.assignments)
        print("-" * 50)
        print(f"{'Total Cost':>35}: {total:>6.2f}")
    
    def visualize(
        self,
        width: int = 800,
        height: int = 600
    ) -> go.Figure:
        """
        Create a network visualization of the assignment.
        
        Returns
        -------
        plotly.graph_objects.Figure
            Network diagram showing assignments
        """
        if not self._is_solved:
            self.solve()
        
        fig = go.Figure()
        
        # Position rows (workers) on left, columns (tasks) on right
        n_rows = len(self.row_names)
        n_cols = len(self.col_names)
        
        row_y = np.linspace(1, 0, n_rows)
        col_y = np.linspace(1, 0, n_cols)
        
        # Draw non-assigned connections (light gray, dashed)
        for i in range(n_rows):
            for j in range(n_cols):
                is_assigned = any(ai == i and aj == j for ai, aj in self.assignments)
                if not is_assigned:
                    fig.add_trace(go.Scatter(
                        x=[0, 1],
                        y=[row_y[i], col_y[j]],
                        mode='lines',
                        line=dict(color='rgba(200,200,200,0.3)', width=1, dash='dot'),
                        hovertemplate=f"{self.row_names[i]} → {self.col_names[j]}<br>Cost: {self.costs[i,j]:.0f}<extra></extra>",
                        showlegend=False
                    ))
        
        # Draw assigned connections (bold, colored)
        for i, j in self.assignments:
            fig.add_trace(go.Scatter(
                x=[0, 1],
                y=[row_y[i], col_y[j]],
                mode='lines',
                line=dict(color='#27ae60', width=4),
                hovertemplate=f"<b>ASSIGNED</b><br>{self.row_names[i]} → {self.col_names[j]}<br>Cost: {self.costs[i,j]:.0f}<extra></extra>",
                showlegend=False
            ))
        
        # Draw row nodes (workers) on left
        fig.add_trace(go.Scatter(
            x=[0] * n_rows,
            y=row_y.tolist(),
            mode='markers+text',
            marker=dict(size=35, color='#3498db', line=dict(color='white', width=2)),
            text=self.row_names,
            textposition='middle left',
            textfont=dict(size=12),
            hovertemplate="%{text}<extra></extra>",
            showlegend=False
        ))
        
        # Draw column nodes (tasks) on right
        fig.add_trace(go.Scatter(
            x=[1] * n_cols,
            y=col_y.tolist(),
            mode='markers+text',
            marker=dict(size=35, color='#e74c3c', line=dict(color='white', width=2)),
            text=self.col_names,
            textposition='middle right',
            textfont=dict(size=12),
            hovertemplate="%{text}<extra></extra>",
            showlegend=False
        ))
        
        total_cost = sum(self.costs[i, j] for i, j in self.assignments)
        
        fig.update_layout(
            title=dict(
                text=f"{self.name}<br><sub>{'Maximum' if self.maximize else 'Minimum'} "
                     f"Total Cost: {total_cost:.0f}</sub>",
                x=0.5
            ),
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-0.3, 1.3]),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            width=width,
            height=height,
            template='plotly_white'
        )
        
        return fig

