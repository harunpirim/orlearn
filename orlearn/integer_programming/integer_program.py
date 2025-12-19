"""
Integer Programming Problem Class
=================================

This module provides a class for formulating and solving Integer and
Mixed Integer Programming problems using PuLP.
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


class IntegerProgram(ORProblem):
    """
    Integer and Mixed Integer Programming problem solver.
    
    This class extends linear programming to handle integer variables,
    which is essential for many real-world optimization problems.
    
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
    >>> # Knapsack Problem
    >>> prob = IntegerProgram("Knapsack", sense="maximize")
    >>> 
    >>> # Add binary variables (include item or not)
    >>> prob.add_binary_variables(["laptop", "camera", "book", "phone"])
    >>> 
    >>> # Objective: maximize total value
    >>> prob.set_objective({
    ...     "laptop": 1000, "camera": 500, "book": 100, "phone": 800
    ... })
    >>> 
    >>> # Constraint: weight limit
    >>> prob.add_constraint(
    ...     {"laptop": 3, "camera": 1, "book": 0.5, "phone": 0.3},
    ...     "<=", 4, "Weight Limit"
    ... )
    >>> 
    >>> solution = prob.solve()
    """
    
    def __init__(
        self,
        name: str = "Integer Program",
        sense: str = "maximize",
        verbose: bool = False
    ):
        super().__init__(name=name, verbose=verbose)
        
        if pulp is None:
            raise ImportError(
                "PuLP is required. Install with: pip install pulp"
            )
        
        self.sense = sense.lower()
        self._variables: dict[str, pulp.LpVariable] = {}
        self._constraints: list[tuple] = []
        self._objective: dict[str, float] = {}
        
        lp_sense = pulp.LpMaximize if self.sense == 'maximize' else pulp.LpMinimize
        self._problem = pulp.LpProblem(name, lp_sense)
    
    def add_variable(
        self,
        name: str,
        lower_bound: float = 0,
        upper_bound: Optional[float] = None,
        var_type: str = 'integer'
    ) -> None:
        """
        Add an integer or continuous variable.
        
        Parameters
        ----------
        name : str
            Variable name
        lower_bound : float
            Lower bound (default: 0)
        upper_bound : float, optional
            Upper bound
        var_type : str
            'integer', 'binary', or 'continuous'
        """
        cat_map = {
            'integer': pulp.LpInteger,
            'binary': pulp.LpBinary,
            'continuous': pulp.LpContinuous,
        }
        
        cat = cat_map.get(var_type.lower(), pulp.LpInteger)
        
        var = pulp.LpVariable(
            name,
            lowBound=lower_bound,
            upBound=upper_bound,
            cat=cat
        )
        self._variables[name] = var
        self._log(f"Added {var_type} variable: {name}")
    
    def add_integer_variables(
        self,
        names: list[str],
        lower_bound: float = 0,
        upper_bound: Optional[float] = None
    ) -> None:
        """Add multiple integer variables."""
        for name in names:
            self.add_variable(name, lower_bound, upper_bound, 'integer')
    
    def add_binary_variables(self, names: list[str]) -> None:
        """Add multiple binary (0-1) variables."""
        for name in names:
            self.add_variable(name, var_type='binary')
    
    def add_continuous_variables(
        self,
        names: list[str],
        lower_bound: float = 0,
        upper_bound: Optional[float] = None
    ) -> None:
        """Add multiple continuous variables (for MIP)."""
        for name in names:
            self.add_variable(name, lower_bound, upper_bound, 'continuous')
    
    def set_objective(self, coefficients: dict[str, float]) -> None:
        """
        Set the objective function.
        
        Parameters
        ----------
        coefficients : dict
            Variable name to coefficient mapping
        """
        self._objective = coefficients
        
        expr = pulp.lpSum(
            coef * self._variables[var_name]
            for var_name, coef in coefficients.items()
        )
        self._problem += expr
        
        self._log(f"Set objective: {self.sense} " + 
                 " + ".join(f"{c}*{v}" for v, c in coefficients.items()))
    
    def add_constraint(
        self,
        coefficients: dict[str, float],
        sense: str,
        rhs: float,
        name: Optional[str] = None
    ) -> None:
        """
        Add a constraint.
        
        Parameters
        ----------
        coefficients : dict
            Variable coefficients
        sense : str
            '<=', '>=', or '='
        rhs : float
            Right-hand side value
        name : str, optional
            Constraint name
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
        else:
            self._problem += expr == rhs, name
        
        self._constraints.append((name, coefficients, sense, rhs))
        self._log(f"Added constraint: {name}")
    
    def solve(
        self, 
        time_limit: int = 300,
        gap: float = 0.0
    ) -> Solution:
        """
        Solve the integer program.
        
        Parameters
        ----------
        time_limit : int
            Time limit in seconds
        gap : float
            MIP gap tolerance (0.01 = 1%)
        
        Returns
        -------
        Solution
            Solution object with results
        """
        self._log(f"\n{'='*60}")
        self._log(f"Solving: {self.name}")
        self._log(f"{'='*60}")
        
        # Configure solver
        solver = pulp.PULP_CBC_CMD(
            msg=0,
            timeLimit=time_limit,
            gapRel=gap
        )
        
        # Solve
        status = self._problem.solve(solver)
        status_str = pulp.LpStatus[status]
        
        self._log(f"\nSolver Status: {status_str}")
        
        if status != pulp.LpStatusOptimal:
            self.solution = Solution(
                status=status_str.lower(),
                method='branch_and_cut'
            )
            self._is_solved = True
            return self.solution
        
        # Extract solution
        variables = {}
        for var_name, var in self._variables.items():
            val = var.varValue
            # Round near-integers
            if abs(val - round(val)) < 1e-6:
                val = round(val)
            variables[var_name] = val
        
        objective_value = pulp.value(self._problem.objective)
        
        self._log("\n--- OPTIMAL SOLUTION ---")
        for var_name, value in variables.items():
            self._log(f"  {var_name}* = {value}")
        self._log(f"  Z* = {objective_value:.4f}")
        
        self.solution = Solution(
            status='optimal',
            objective_value=float(objective_value),
            variables=variables,
            method='branch_and_cut',
            details={
                'solver': 'CBC',
                'n_variables': len(self._variables),
                'n_constraints': len(self._constraints),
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
            Interactive visualization
        """
        if not self._is_solved:
            self.solve()
        
        if not self.solution.is_optimal():
            raise ValueError("No optimal solution to visualize")
        
        var_names = list(self.solution.variables.keys())
        var_values = list(self.solution.variables.values())
        
        # Determine colors based on variable type
        colors = []
        for name in var_names:
            var = self._variables[name]
            if var.cat == pulp.LpBinary:
                colors.append('#27ae60' if var.varValue == 1 else '#e74c3c')
            elif var.cat == pulp.LpInteger:
                colors.append('#3498db')
            else:
                colors.append('#9b59b6')
        
        fig = go.Figure()
        
        fig.add_trace(go.Bar(
            x=var_names,
            y=var_values,
            marker_color=colors,
            text=[f"{v:.0f}" if v == int(v) else f"{v:.2f}" for v in var_values],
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
    
    def get_formulation(self) -> str:
        """Get string representation of the IP formulation."""
        lines = [f"Integer Program: {self.name}", ""]
        
        sense_str = self.sense.capitalize()
        obj_terms = " + ".join(f"{c}*{v}" for v, c in self._objective.items())
        lines.append(f"{sense_str}: Z = {obj_terms}")
        lines.append("")
        lines.append("Subject to:")
        
        for name, coeffs, sense, rhs in self._constraints:
            terms = " + ".join(f"{c}*{v}" for v, c in coeffs.items())
            lines.append(f"  {name}: {terms} {sense} {rhs}")
        
        lines.append("")
        lines.append("Variable Types:")
        for var_name, var in self._variables.items():
            var_type = {
                pulp.LpBinary: "Binary",
                pulp.LpInteger: "Integer",
                pulp.LpContinuous: "Continuous"
            }.get(var.cat, "Unknown")
            lines.append(f"  {var_name}: {var_type}")
        
        return "\n".join(lines)



