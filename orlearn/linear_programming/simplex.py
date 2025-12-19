"""
Simplex Algorithm Implementation
================================

This module provides a step-by-step educational implementation of the 
Simplex algorithm for solving Linear Programming problems.

Key Concepts
------------
- Slack variables: Convert inequalities to equalities
- Basic/Non-basic variables: Variables in/out of the current basis
- Pivot operation: Moving from one vertex to an adjacent one
- Optimality condition: No improving direction exists
- Reduced costs: Rate of objective improvement per unit increase
"""

import numpy as np
from typing import Optional
from dataclasses import dataclass
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from orlearn.core.base import ORProblem, Solution
from orlearn.core.utils import format_number, print_table


@dataclass
class SimplexTableau:
    """
    Represents a simplex tableau at a given iteration.
    
    Attributes
    ----------
    iteration : int
        Current iteration number
    basis : list of int
        Indices of basic variables
    tableau : np.ndarray
        The tableau matrix
    basic_vars : list of str
        Names of basic variables
    all_vars : list of str
        Names of all variables
    z_value : float
        Current objective function value
    """
    iteration: int
    basis: list
    tableau: np.ndarray
    basic_vars: list
    all_vars: list
    z_value: float
    
    def __str__(self) -> str:
        """Create a string representation of the tableau."""
        lines = [f"\n=== Iteration {self.iteration} ==="]
        lines.append(f"Basic Variables: {self.basic_vars}")
        lines.append(f"Current Z = {self.z_value:.4f}")
        lines.append("")
        
        # Header
        header = ["Basic"] + self.all_vars + ["RHS"]
        lines.append(" | ".join(f"{h:>8}" for h in header))
        lines.append("-" * (10 * len(header)))
        
        # Rows
        for i, (basic_var, row) in enumerate(zip(self.basic_vars, self.tableau[:-1])):
            row_str = [f"{basic_var:>8}"]
            row_str.extend(f"{val:>8.3f}" for val in row)
            lines.append(" | ".join(row_str))
        
        # Z row
        z_row = ["Z"]
        z_row.extend(f"{val:>8.3f}" for val in self.tableau[-1])
        lines.append("-" * (10 * len(header)))
        lines.append(" | ".join(z_row))
        
        return "\n".join(lines)


class SimplexSolver(ORProblem):
    """
    Educational implementation of the Simplex algorithm.
    
    This solver shows step-by-step iterations of the simplex method,
    making it ideal for learning how the algorithm works.
    
    Parameters
    ----------
    c : array-like
        Objective function coefficients (for maximization)
    A : array-like
        Constraint coefficient matrix (m x n)
    b : array-like
        Right-hand side values (m,)
    constraint_types : list of str, optional
        Type of each constraint: '<=', '>=', or '='
        Default: all '<=' constraints
    var_names : list of str, optional
        Names for decision variables
    name : str
        Problem name
    verbose : bool
        Print step-by-step progress
    
    Attributes
    ----------
    tableaus : list of SimplexTableau
        History of all tableaus during solving
    
    Example
    -------
    >>> # Maximize 3x + 2y
    >>> # Subject to: x + y <= 4, 2x + y <= 5
    >>> solver = SimplexSolver(
    ...     c=[3, 2],
    ...     A=[[1, 1], [2, 1]],
    ...     b=[4, 5],
    ...     verbose=True
    ... )
    >>> solution = solver.solve()
    >>> for tableau in solver.tableaus:
    ...     print(tableau)
    """
    
    def __init__(
        self,
        c: list,
        A: list,
        b: list,
        constraint_types: Optional[list] = None,
        var_names: Optional[list] = None,
        name: str = "LP Problem (Simplex)",
        verbose: bool = False
    ):
        super().__init__(name=name, verbose=verbose)
        
        self.c = np.array(c, dtype=float)
        self.A = np.array(A, dtype=float)
        self.b = np.array(b, dtype=float)
        
        self.n_vars = len(c)  # Original decision variables
        self.n_constraints = len(b)
        
        self.constraint_types = constraint_types or ['<='] * self.n_constraints
        self.var_names = var_names or [f'x{i+1}' for i in range(self.n_vars)]
        
        # Will store iteration history
        self.tableaus: list[SimplexTableau] = []
        
    def solve(self, max_iterations: int = 100) -> Solution:
        """
        Solve the LP using the Simplex algorithm.
        
        Parameters
        ----------
        max_iterations : int
            Maximum number of pivot operations
        
        Returns
        -------
        Solution
            Solution object with optimal values
        """
        self._log(f"\n{'='*60}")
        self._log(f"Solving with Simplex Method: {self.name}")
        self._log(f"{'='*60}")
        
        # Step 1: Convert to standard form (add slack variables)
        tableau, all_var_names, basis = self._setup_initial_tableau()
        
        self._log("\n--- Initial Tableau ---")
        
        iteration = 0
        self.tableaus = []
        
        while iteration < max_iterations:
            # Record current tableau
            basic_vars = [all_var_names[i] for i in basis]
            z_value = -tableau[-1, -1]  # Negative because we store -z
            
            current_tableau = SimplexTableau(
                iteration=iteration,
                basis=list(basis),
                tableau=tableau.copy(),
                basic_vars=basic_vars,
                all_vars=all_var_names,
                z_value=z_value
            )
            self.tableaus.append(current_tableau)
            
            if self.verbose:
                print(current_tableau)
            
            # Step 2: Check for optimality (all reduced costs <= 0)
            reduced_costs = tableau[-1, :-1]
            
            if np.all(reduced_costs <= 1e-10):
                self._log("\n✓ Optimal solution found! (All reduced costs ≤ 0)")
                break
            
            # Step 3: Select entering variable (most positive reduced cost)
            entering_col = np.argmax(reduced_costs)
            self._log(f"\nEntering variable: {all_var_names[entering_col]} "
                     f"(reduced cost = {reduced_costs[entering_col]:.4f})")
            
            # Step 4: Minimum ratio test for leaving variable
            column = tableau[:-1, entering_col]
            rhs = tableau[:-1, -1]
            
            ratios = np.full(self.n_constraints, np.inf)
            for i in range(self.n_constraints):
                if column[i] > 1e-10:
                    ratios[i] = rhs[i] / column[i]
            
            if np.all(np.isinf(ratios)):
                self._log("\n✗ Problem is UNBOUNDED! (No leaving variable)")
                self.solution = Solution(status='unbounded', method='simplex')
                self._is_solved = True
                return self.solution
            
            leaving_row = np.argmin(ratios)
            self._log(f"Leaving variable: {all_var_names[basis[leaving_row]]} "
                     f"(ratio = {ratios[leaving_row]:.4f})")
            
            # Step 5: Pivot operation
            self._log(f"Pivot element: tableau[{leaving_row}, {entering_col}] = "
                     f"{tableau[leaving_row, entering_col]:.4f}")
            
            tableau = self._pivot(tableau, leaving_row, entering_col)
            basis[leaving_row] = entering_col
            
            iteration += 1
        
        if iteration >= max_iterations:
            self._log(f"\n⚠ Maximum iterations ({max_iterations}) reached")
            self.solution = Solution(status='max_iterations', method='simplex')
            self._is_solved = True
            return self.solution
        
        # Extract solution
        variables = {}
        for i, var_name in enumerate(self.var_names):
            if i in basis:
                row_idx = basis.index(i)
                variables[var_name] = float(tableau[row_idx, -1])
            else:
                variables[var_name] = 0.0
        
        optimal_value = -tableau[-1, -1]
        
        self._log(f"\n--- OPTIMAL SOLUTION ---")
        for var, val in variables.items():
            self._log(f"  {var}* = {val:.4f}")
        self._log(f"  Z* = {optimal_value:.4f}")
        
        self.solution = Solution(
            status='optimal',
            objective_value=float(optimal_value),
            variables=variables,
            iterations=iteration,
            method='simplex',
            details={
                'final_basis': list(basis),
                'tableaus': self.tableaus,
            }
        )
        self._is_solved = True
        
        return self.solution
    
    def _setup_initial_tableau(self) -> tuple:
        """
        Convert to standard form and create initial simplex tableau.
        
        Returns
        -------
        tableau : np.ndarray
            Initial simplex tableau
        var_names : list
            Names of all variables (original + slack)
        basis : list
            Initial basic variable indices
        """
        n_slack = sum(1 for ct in self.constraint_types if ct in ['<=', '>='])
        total_vars = self.n_vars + n_slack
        
        # Create tableau: [A | I | b] with z-row
        tableau = np.zeros((self.n_constraints + 1, total_vars + 1))
        
        # Fill in A matrix
        tableau[:self.n_constraints, :self.n_vars] = self.A
        
        # Fill in RHS
        tableau[:self.n_constraints, -1] = self.b
        
        # Add slack/surplus variables
        slack_idx = self.n_vars
        basis = []
        
        all_var_names = list(self.var_names)
        
        for i, ct in enumerate(self.constraint_types):
            if ct == '<=':
                tableau[i, slack_idx] = 1  # Add slack
                all_var_names.append(f's{i+1}')
                basis.append(slack_idx)
                slack_idx += 1
            elif ct == '>=':
                tableau[i, slack_idx] = -1  # Subtract surplus
                all_var_names.append(f's{i+1}')
                # Note: For >= constraints, we'd need artificial variables
                # This simplified version assumes <= constraints
                basis.append(slack_idx)
                slack_idx += 1
            else:  # '='
                # Would need artificial variable - simplified here
                basis.append(slack_idx)
                slack_idx += 1
        
        # Z-row: -c coefficients (we're maximizing, so -c for standard form)
        tableau[-1, :self.n_vars] = -self.c
        
        return tableau, all_var_names, basis
    
    def _pivot(
        self, 
        tableau: np.ndarray, 
        pivot_row: int, 
        pivot_col: int
    ) -> np.ndarray:
        """
        Perform a pivot operation on the tableau.
        
        Parameters
        ----------
        tableau : np.ndarray
            Current tableau
        pivot_row : int
            Row index of pivot element
        pivot_col : int
            Column index of pivot element
        
        Returns
        -------
        np.ndarray
            Updated tableau after pivot
        """
        new_tableau = tableau.copy()
        pivot_element = tableau[pivot_row, pivot_col]
        
        # Scale pivot row
        new_tableau[pivot_row] = tableau[pivot_row] / pivot_element
        
        # Eliminate in other rows
        for i in range(len(tableau)):
            if i != pivot_row:
                multiplier = tableau[i, pivot_col]
                new_tableau[i] = tableau[i] - multiplier * new_tableau[pivot_row]
        
        return new_tableau
    
    def visualize(
        self,
        show_all_iterations: bool = True,
        width: int = 900,
        height: int = 500
    ) -> go.Figure:
        """
        Visualize the simplex iterations.
        
        Parameters
        ----------
        show_all_iterations : bool
            If True, show all iterations; otherwise just initial and final
        width : int
            Figure width
        height : int
            Figure height
        
        Returns
        -------
        plotly.graph_objects.Figure
            Interactive visualization
        """
        if not self._is_solved:
            self.solve()
        
        if not self.tableaus:
            raise ValueError("No tableaus to visualize")
        
        # Create figure showing Z value progression
        iterations = [t.iteration for t in self.tableaus]
        z_values = [t.z_value for t in self.tableaus]
        
        fig = make_subplots(
            rows=2, cols=1,
            subplot_titles=('Objective Value Progression', 'Variable Values'),
            vertical_spacing=0.15
        )
        
        # Plot Z progression
        fig.add_trace(
            go.Scatter(
                x=iterations,
                y=z_values,
                mode='lines+markers',
                name='Objective (Z)',
                line=dict(color='#e74c3c', width=3),
                marker=dict(size=10)
            ),
            row=1, col=1
        )
        
        # Plot variable values at each iteration
        if self.solution.is_optimal():
            final_tableau = self.tableaus[-1]
            
            # Create bar chart of final variable values
            var_names = list(self.solution.variables.keys())
            var_values = list(self.solution.variables.values())
            
            fig.add_trace(
                go.Bar(
                    x=var_names,
                    y=var_values,
                    name='Optimal Values',
                    marker_color='#3498db'
                ),
                row=2, col=1
            )
        
        fig.update_layout(
            title=dict(
                text=f"Simplex Algorithm Progress - {self.name}",
                x=0.5
            ),
            width=width,
            height=height,
            showlegend=True,
            template='plotly_white'
        )
        
        fig.update_xaxes(title_text="Iteration", row=1, col=1)
        fig.update_yaxes(title_text="Z Value", row=1, col=1)
        fig.update_xaxes(title_text="Variable", row=2, col=1)
        fig.update_yaxes(title_text="Value", row=2, col=1)
        
        return fig
    
    def get_iteration_details(self, iteration: int) -> str:
        """Get detailed information about a specific iteration."""
        if iteration >= len(self.tableaus):
            return f"Iteration {iteration} not found. Only {len(self.tableaus)} iterations."
        
        return str(self.tableaus[iteration])



