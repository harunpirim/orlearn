"""
General Linear Programming Problem Class
=========================================

This module provides a general-purpose LP problem class that uses PuLP
for solving. It's designed for larger problems where graphical or manual
simplex methods are impractical.
"""

import numpy as np
from typing import Optional, Union
import plotly.graph_objects as go
from plotly.subplots import make_subplots

try:
    import pulp
except ImportError:
    pulp = None

from orlearn.core.base import ORProblem, Solution
from orlearn.core.utils import format_constraint, format_objective


class LPProblem(ORProblem):
    """
    General Linear Programming problem formulation and solver.
    
    This class provides a flexible way to formulate and solve LP problems
    of any size using the PuLP library.
    
    Parameters
    ----------
    name : str
        Problem name
    sense : str
        'maximize' or 'minimize'
    verbose : bool
        Print solving progress
    
    Example
    -------
    >>> from orlearn.linear_programming import LPProblem
    >>> 
    >>> # Create problem
    >>> prob = LPProblem("Production Planning", sense="maximize")
    >>> 
    >>> # Add variables
    >>> prob.add_variable("chairs", lower_bound=0)
    >>> prob.add_variable("tables", lower_bound=0)
    >>> 
    >>> # Set objective: 45*chairs + 80*tables
    >>> prob.set_objective({"chairs": 45, "tables": 80})
    >>> 
    >>> # Add constraints
    >>> prob.add_constraint({"chairs": 5, "tables": 20}, "<=", 400, "Wood")
    >>> prob.add_constraint({"chairs": 10, "tables": 15}, "<=", 450, "Labor")
    >>> 
    >>> # Solve
    >>> solution = prob.solve()
    >>> print(f"Make {solution.variables['chairs']:.0f} chairs")
    >>> print(f"Make {solution.variables['tables']:.0f} tables")
    >>> print(f"Profit: ${solution.objective_value:.2f}")
    """
    
    def __init__(
        self,
        name: str = "LP Problem",
        sense: str = "maximize",
        verbose: bool = False
    ):
        super().__init__(name=name, verbose=verbose)
        
        if pulp is None:
            raise ImportError(
                "PuLP is required for LPProblem. Install with: pip install pulp"
            )
        
        self.sense = sense.lower()
        self._variables: dict[str, pulp.LpVariable] = {}
        self._constraints: list[tuple] = []  # (name, expr, sense, rhs)
        self._objective: dict[str, float] = {}
        
        # PuLP problem object
        lp_sense = pulp.LpMaximize if self.sense == 'maximize' else pulp.LpMinimize
        self._problem = pulp.LpProblem(name, lp_sense)
    
    def add_variable(
        self,
        name: str,
        lower_bound: float = 0,
        upper_bound: Optional[float] = None,
        var_type: str = 'continuous'
    ) -> None:
        """
        Add a decision variable to the problem.
        
        Parameters
        ----------
        name : str
            Variable name
        lower_bound : float
            Lower bound (default: 0 for non-negativity)
        upper_bound : float, optional
            Upper bound (None for unbounded)
        var_type : str
            'continuous', 'integer', or 'binary'
        """
        cat_map = {
            'continuous': pulp.LpContinuous,
            'integer': pulp.LpInteger,
            'binary': pulp.LpBinary,
        }
        
        cat = cat_map.get(var_type.lower(), pulp.LpContinuous)
        
        var = pulp.LpVariable(
            name,
            lowBound=lower_bound,
            upBound=upper_bound,
            cat=cat
        )
        self._variables[name] = var
        self._log(f"Added variable: {name} (lb={lower_bound}, ub={upper_bound})")
    
    def add_variables(
        self,
        names: list[str],
        lower_bound: float = 0,
        upper_bound: Optional[float] = None,
        var_type: str = 'continuous'
    ) -> None:
        """Add multiple variables with the same bounds."""
        for name in names:
            self.add_variable(name, lower_bound, upper_bound, var_type)
    
    def set_objective(self, coefficients: dict[str, float]) -> None:
        """
        Set the objective function.
        
        Parameters
        ----------
        coefficients : dict
            Mapping of variable names to coefficients
        
        Example
        -------
        >>> prob.set_objective({"x": 3, "y": 2})  # 3x + 2y
        """
        self._objective = coefficients
        
        expr = pulp.lpSum(
            coef * self._variables[var_name]
            for var_name, coef in coefficients.items()
        )
        self._problem += expr
        
        self._log(f"Objective: {self.sense} " + 
                 " + ".join(f"{c}*{v}" for v, c in coefficients.items()))
    
    def add_constraint(
        self,
        coefficients: dict[str, float],
        sense: str,
        rhs: float,
        name: Optional[str] = None
    ) -> None:
        """
        Add a constraint to the problem.
        
        Parameters
        ----------
        coefficients : dict
            Variable coefficients in the constraint
        sense : str
            '<=', '>=', or '='
        rhs : float
            Right-hand side value
        name : str, optional
            Constraint name
        
        Example
        -------
        >>> prob.add_constraint({"x": 1, "y": 1}, "<=", 4, "Resource A")
        """
        name = name or f"C{len(self._constraints) + 1}"
        
        expr = pulp.lpSum(
            coef * self._variables[var_name]
            for var_name, coef in coefficients.items()
        )
        
        if sense == '<=':
            self._problem += expr <= rhs, name
        elif sense == '>=':
            self._problem += expr >= rhs, name
        else:  # '='
            self._problem += expr == rhs, name
        
        self._constraints.append((name, coefficients, sense, rhs))
        self._log(f"Added constraint: {name}")
    
    def solve(self, solver: Optional[str] = None, time_limit: int = 300) -> Solution:
        """
        Solve the LP problem.
        
        Parameters
        ----------
        solver : str, optional
            Solver to use ('CBC', 'GLPK', etc.). Default uses CBC.
        time_limit : int
            Time limit in seconds
        
        Returns
        -------
        Solution
            Solution object with results
        """
        self._log(f"\n{'='*60}")
        self._log(f"Solving: {self.name}")
        self._log(f"{'='*60}")
        
        # Select solver
        if solver is None:
            selected_solver = pulp.PULP_CBC_CMD(msg=0, timeLimit=time_limit)
        else:
            selected_solver = pulp.getSolver(solver, msg=0, timeLimit=time_limit)
        
        # Solve
        status = self._problem.solve(selected_solver)
        status_str = pulp.LpStatus[status]
        
        self._log(f"\nSolver Status: {status_str}")
        
        if status != pulp.LpStatusOptimal:
            self.solution = Solution(
                status=status_str.lower(),
                method='pulp'
            )
            self._is_solved = True
            return self.solution
        
        # Extract solution
        variables = {
            var_name: var.varValue
            for var_name, var in self._variables.items()
        }
        
        objective_value = pulp.value(self._problem.objective)
        
        self._log("\n--- OPTIMAL SOLUTION ---")
        for var_name, value in variables.items():
            self._log(f"  {var_name}* = {value:.4f}")
        self._log(f"  Z* = {objective_value:.4f}")
        
        self.solution = Solution(
            status='optimal',
            objective_value=float(objective_value),
            variables=variables,
            method='pulp',
            details={
                'solver': str(selected_solver),
                'constraints': len(self._constraints),
            }
        )
        self._is_solved = True
        
        return self.solution
    
    def visualize(
        self,
        width: int = 800,
        height: int = 500
    ) -> go.Figure:
        """
        Visualize the solution.
        
        Returns
        -------
        plotly.graph_objects.Figure
            Bar chart of variable values
        """
        if not self._is_solved:
            self.solve()
        
        if not self.solution.is_optimal():
            raise ValueError("No optimal solution to visualize")
        
        var_names = list(self.solution.variables.keys())
        var_values = list(self.solution.variables.values())
        
        # Color by value
        colors = ['#3498db' if v > 0 else '#e74c3c' for v in var_values]
        
        fig = go.Figure()
        
        fig.add_trace(go.Bar(
            x=var_names,
            y=var_values,
            marker_color=colors,
            text=[f"{v:.2f}" for v in var_values],
            textposition='auto',
        ))
        
        fig.update_layout(
            title=dict(
                text=f"{self.name}<br><sub>Optimal Value: Z* = {self.solution.objective_value:.2f}</sub>",
                x=0.5
            ),
            xaxis_title="Variable",
            yaxis_title="Value",
            width=width,
            height=height,
            template='plotly_white'
        )
        
        return fig
    
    def sensitivity_analysis(self) -> dict:
        """
        Perform sensitivity analysis on the optimal solution.
        
        Returns
        -------
        dict
            Shadow prices and reduced costs
        """
        if not self._is_solved or not self.solution.is_optimal():
            self.solve()
        
        # Get shadow prices (dual values)
        shadow_prices = {}
        for name, constraint in self._problem.constraints.items():
            shadow_prices[name] = constraint.pi if hasattr(constraint, 'pi') else None
        
        # Get reduced costs
        reduced_costs = {}
        for var_name, var in self._variables.items():
            reduced_costs[var_name] = var.dj if hasattr(var, 'dj') else None
        
        return {
            'shadow_prices': shadow_prices,
            'reduced_costs': reduced_costs,
        }
    
    def get_formulation(self) -> str:
        """Get a string representation of the problem formulation."""
        lines = [f"Problem: {self.name}", ""]
        
        # Objective
        sense_str = self.sense.capitalize()
        obj_terms = " + ".join(
            f"{c}*{v}" for v, c in self._objective.items()
        )
        lines.append(f"{sense_str}: Z = {obj_terms}")
        lines.append("")
        lines.append("Subject to:")
        
        # Constraints
        for name, coeffs, sense, rhs in self._constraints:
            terms = " + ".join(f"{c}*{v}" for v, c in coeffs.items())
            lines.append(f"  {name}: {terms} {sense} {rhs}")
        
        # Bounds
        lines.append("")
        for var_name, var in self._variables.items():
            lb = var.lowBound if var.lowBound is not None else "-∞"
            ub = var.upBound if var.upBound is not None else "∞"
            lines.append(f"  {lb} ≤ {var_name} ≤ {ub}")
        
        return "\n".join(lines)



