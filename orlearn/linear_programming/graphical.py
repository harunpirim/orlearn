"""
Graphical Method for Linear Programming
========================================

This module implements the graphical method for solving 2-variable LP problems.
The graphical method is excellent for educational purposes as it provides
visual intuition for LP concepts.

Key Concepts Demonstrated
-------------------------
- Feasible region: The set of all points satisfying all constraints
- Corner points (vertices): Extreme points of the feasible region
- Optimal solution: Always occurs at a corner point (for bounded problems)
- Isoprofit/Isocost lines: Lines of equal objective value
"""

import numpy as np
from typing import Optional
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from orlearn.core.base import ORProblem, Solution
from orlearn.core.utils import format_constraint, format_objective


class GraphicalLP(ORProblem):
    """
    Solve 2-variable Linear Programming problems using the graphical method.
    
    The graphical method finds the optimal solution by:
    1. Plotting all constraints to identify the feasible region
    2. Finding all corner points (vertices) of the feasible region
    3. Evaluating the objective function at each corner point
    4. Selecting the corner point that optimizes the objective
    
    Parameters
    ----------
    objective : list of float
        Coefficients [c1, c2] of the objective function: c1*x + c2*y
    constraints : list of tuples
        Each constraint is ([a, b], rhs, type) where:
        - [a, b]: coefficients of x and y
        - rhs: right-hand side value
        - type: '<=', '>=', or '='
    sense : str
        'maximize' or 'minimize'
    var_names : list of str, optional
        Names for the two variables (default: ['x', 'y'])
    name : str
        Problem name for display
    verbose : bool
        If True, print step-by-step solution process
    
    Attributes
    ----------
    feasible_region : np.ndarray
        Vertices of the feasible region polygon
    corner_points : list of tuples
        All corner points of the feasible region
    
    Example
    -------
    >>> # Maximize 3x + 2y
    >>> # Subject to: x + y <= 4, 2x + y <= 5, x,y >= 0
    >>> problem = GraphicalLP(
    ...     objective=[3, 2],
    ...     constraints=[
    ...         ([1, 1], 4, '<='),
    ...         ([2, 1], 5, '<='),
    ...     ],
    ...     sense='maximize'
    ... )
    >>> solution = problem.solve()
    >>> print(f"Optimal: x={solution.variables['x']}, y={solution.variables['y']}")
    >>> print(f"Maximum value: {solution.objective_value}")
    >>> fig = problem.visualize()  # Interactive Plotly figure
    >>> fig.show()
    """
    
    def __init__(
        self,
        objective: list[float],
        constraints: list[tuple],
        sense: str = 'maximize',
        var_names: Optional[list[str]] = None,
        name: str = "Linear Programming Problem",
        verbose: bool = False
    ):
        super().__init__(name=name, verbose=verbose)
        
        if len(objective) != 2:
            raise ValueError("Graphical method requires exactly 2 variables")
        
        self.objective = np.array(objective, dtype=float)
        self.constraints = constraints
        self.sense = sense.lower()
        self.var_names = var_names or ['x', 'y']
        
        # Will be computed during solve
        self.corner_points: list[tuple] = []
        self.feasible_region: Optional[np.ndarray] = None
        self._x_range = (0, 10)
        self._y_range = (0, 10)
    
    def solve(self) -> Solution:
        """
        Solve the LP problem using the graphical method.
        
        Returns
        -------
        Solution
            Solution object with optimal values and solution details
        
        Notes
        -----
        The algorithm:
        1. Add non-negativity constraints (x >= 0, y >= 0)
        2. Find all intersection points of constraint lines
        3. Filter points that satisfy all constraints (corner points)
        4. Evaluate objective at each corner point
        5. Select the best corner point based on sense (max/min)
        """
        self._log(f"\n{'='*60}")
        self._log(f"Solving: {self.name}")
        self._log(f"{'='*60}")
        
        # Step 1: Display the formulation
        self._log(f"\n{format_objective(self.objective.tolist(), self.sense, self.var_names)}")
        self._log("\nSubject to:")
        for i, (coeffs, rhs, ctype) in enumerate(self.constraints):
            self._log(f"  {format_constraint(coeffs, rhs, ctype, self.var_names)}")
        self._log(f"  {self.var_names[0]}, {self.var_names[1]} ≥ 0")
        
        # Step 2: Build the constraint matrix including non-negativity
        all_constraints = list(self.constraints)
        
        # Step 3: Find all intersection points
        self._log("\n--- Finding Intersection Points ---")
        intersections = self._find_all_intersections()
        
        # Step 4: Filter feasible corner points
        self._log("\n--- Checking Feasibility ---")
        self.corner_points = []
        for point in intersections:
            if self._is_feasible(point):
                self.corner_points.append(point)
                self._log(f"  ({point[0]:.4f}, {point[1]:.4f}) - FEASIBLE ✓")
            else:
                self._log(f"  ({point[0]:.4f}, {point[1]:.4f}) - infeasible")
        
        if not self.corner_points:
            self._log("\nNo feasible region - problem is INFEASIBLE")
            self.solution = Solution(status='infeasible', method='graphical')
            self._is_solved = True
            return self.solution
        
        # Step 5: Evaluate objective at each corner point
        self._log("\n--- Evaluating Objective Function ---")
        evaluations = []
        for point in self.corner_points:
            z = self.objective @ point
            evaluations.append((point, z))
            self._log(f"  Z({point[0]:.4f}, {point[1]:.4f}) = {z:.4f}")
        
        # Step 6: Find optimal
        if self.sense == 'maximize':
            optimal_point, optimal_value = max(evaluations, key=lambda x: x[1])
        else:
            optimal_point, optimal_value = min(evaluations, key=lambda x: x[1])
        
        self._log(f"\n--- OPTIMAL SOLUTION ---")
        self._log(f"  {self.var_names[0]}* = {optimal_point[0]:.4f}")
        self._log(f"  {self.var_names[1]}* = {optimal_point[1]:.4f}")
        self._log(f"  Z* = {optimal_value:.4f}")
        
        # Update range for visualization
        if self.corner_points:
            all_x = [p[0] for p in self.corner_points]
            all_y = [p[1] for p in self.corner_points]
            self._x_range = (0, max(all_x) * 1.5 + 1)
            self._y_range = (0, max(all_y) * 1.5 + 1)
        
        # Create solution object
        self.solution = Solution(
            status='optimal',
            objective_value=float(optimal_value),
            variables={
                self.var_names[0]: float(optimal_point[0]),
                self.var_names[1]: float(optimal_point[1]),
            },
            iterations=len(self.corner_points),
            method='graphical',
            details={
                'corner_points': self.corner_points,
                'evaluations': evaluations,
            }
        )
        self._is_solved = True
        
        return self.solution
    
    def _find_all_intersections(self) -> list[np.ndarray]:
        """Find all intersection points of constraint lines and axes."""
        intersections = []
        
        # Add axis constraints for finding intersections
        # x = 0 (y-axis) and y = 0 (x-axis)
        lines = []
        
        # Convert constraints to line equations: ax + by = c
        for coeffs, rhs, ctype in self.constraints:
            lines.append((coeffs[0], coeffs[1], rhs))
        
        # Add axis lines
        lines.append((1, 0, 0))  # x = 0
        lines.append((0, 1, 0))  # y = 0
        
        # Find all pairwise intersections
        for i in range(len(lines)):
            for j in range(i + 1, len(lines)):
                a1, b1, c1 = lines[i]
                a2, b2, c2 = lines[j]
                
                # Solve 2x2 system
                det = a1 * b2 - a2 * b1
                if abs(det) > 1e-10:  # Lines are not parallel
                    x = (c1 * b2 - c2 * b1) / det
                    y = (a1 * c2 - a2 * c1) / det
                    intersections.append(np.array([x, y]))
        
        return intersections
    
    def _is_feasible(self, point: np.ndarray, tol: float = 1e-6) -> bool:
        """Check if a point satisfies all constraints."""
        x, y = point
        
        # Non-negativity
        if x < -tol or y < -tol:
            return False
        
        # Check all constraints
        for coeffs, rhs, ctype in self.constraints:
            lhs = coeffs[0] * x + coeffs[1] * y
            
            if ctype == '<=':
                if lhs > rhs + tol:
                    return False
            elif ctype == '>=':
                if lhs < rhs - tol:
                    return False
            elif ctype == '=':
                if abs(lhs - rhs) > tol:
                    return False
        
        return True
    
    def visualize(
        self,
        show_isoprofit: bool = True,
        n_isoprofit_lines: int = 5,
        title: Optional[str] = None,
        width: int = 800,
        height: int = 600
    ) -> go.Figure:
        """
        Create an interactive visualization of the LP problem.
        
        Parameters
        ----------
        show_isoprofit : bool
            If True, show isoprofit/isocost lines
        n_isoprofit_lines : int
            Number of isoprofit lines to display
        title : str, optional
            Plot title (uses problem name if not provided)
        width : int
            Figure width in pixels
        height : int
            Figure height in pixels
        
        Returns
        -------
        plotly.graph_objects.Figure
            Interactive Plotly figure
        """
        if not self._is_solved:
            self.solve()
        
        fig = go.Figure()
        
        x_range = self._x_range
        y_range = self._y_range
        
        # Create a grid for the feasible region
        x_grid = np.linspace(0, x_range[1], 200)
        y_grid = np.linspace(0, y_range[1], 200)
        X, Y = np.meshgrid(x_grid, y_grid)
        
        # Compute feasibility for each point
        feasible = np.ones_like(X, dtype=bool)
        for coeffs, rhs, ctype in self.constraints:
            lhs = coeffs[0] * X + coeffs[1] * Y
            if ctype == '<=':
                feasible &= (lhs <= rhs + 1e-6)
            elif ctype == '>=':
                feasible &= (lhs >= rhs - 1e-6)
            else:  # '='
                feasible &= (np.abs(lhs - rhs) < 0.1)
        
        # Non-negativity
        feasible &= (X >= 0) & (Y >= 0)
        
        # Add feasible region as a filled contour
        fig.add_trace(go.Contour(
            x=x_grid,
            y=y_grid,
            z=feasible.astype(int),
            showscale=False,
            contours=dict(
                start=0.5,
                end=1.5,
                size=1,
            ),
            colorscale=[[0, 'rgba(255,255,255,0)'], [1, 'rgba(65,105,225,0.3)']],
            line=dict(width=0),
            hoverinfo='skip',
            name='Feasible Region'
        ))
        
        # Plot constraint lines
        colors = ['#e74c3c', '#2ecc71', '#9b59b6', '#f39c12', '#1abc9c']
        for i, (coeffs, rhs, ctype) in enumerate(self.constraints):
            a, b = coeffs
            color = colors[i % len(colors)]
            
            if abs(b) > 1e-10:
                # y = (rhs - a*x) / b
                x_line = np.array([0, x_range[1]])
                y_line = (rhs - a * x_line) / b
            else:
                # Vertical line: x = rhs/a
                x_line = np.array([rhs/a, rhs/a])
                y_line = np.array([0, y_range[1]])
            
            constraint_str = format_constraint(coeffs, rhs, ctype, self.var_names)
            
            fig.add_trace(go.Scatter(
                x=x_line,
                y=y_line,
                mode='lines',
                name=constraint_str,
                line=dict(color=color, width=2),
                hovertemplate=f'{constraint_str}<extra></extra>'
            ))
        
        # Add isoprofit/isocost lines
        if show_isoprofit and self.solution.is_optimal():
            c1, c2 = self.objective
            z_opt = self.solution.objective_value
            
            if abs(c2) > 1e-10:
                z_values = np.linspace(0, z_opt * 1.2, n_isoprofit_lines)
                
                for z in z_values:
                    x_iso = np.array([0, x_range[1]])
                    y_iso = (z - c1 * x_iso) / c2
                    
                    # Clip to visible range
                    mask = (y_iso >= 0) & (y_iso <= y_range[1])
                    
                    is_optimal = bool(abs(z - z_opt) < 1e-6)
                    
                    fig.add_trace(go.Scatter(
                        x=x_iso.tolist(),
                        y=y_iso.tolist(),
                        mode='lines',
                        line=dict(
                            color='#3498db' if not is_optimal else '#e74c3c',
                            width=2 if is_optimal else 1,
                            dash='dash' if not is_optimal else 'solid'
                        ),
                        name=f'Z = {z:.2f}' if is_optimal else '',
                        showlegend=is_optimal,
                        hovertemplate=f'Z = {z:.2f}<extra></extra>'
                    ))
        
        # Plot corner points
        if self.corner_points:
            cp_x = [p[0] for p in self.corner_points]
            cp_y = [p[1] for p in self.corner_points]
            
            fig.add_trace(go.Scatter(
                x=cp_x,
                y=cp_y,
                mode='markers',
                marker=dict(size=10, color='#2c3e50', symbol='circle'),
                name='Corner Points',
                hovertemplate=(
                    f'{self.var_names[0]}: %{{x:.2f}}<br>'
                    f'{self.var_names[1]}: %{{y:.2f}}<extra></extra>'
                )
            ))
        
        # Highlight optimal point
        if self.solution.is_optimal():
            opt_x = self.solution.variables[self.var_names[0]]
            opt_y = self.solution.variables[self.var_names[1]]
            
            fig.add_trace(go.Scatter(
                x=[opt_x],
                y=[opt_y],
                mode='markers',
                marker=dict(size=15, color='#e74c3c', symbol='star'),
                name=f'Optimal ({opt_x:.2f}, {opt_y:.2f})',
                hovertemplate=(
                    f'<b>OPTIMAL SOLUTION</b><br>'
                    f'{self.var_names[0]}* = {opt_x:.2f}<br>'
                    f'{self.var_names[1]}* = {opt_y:.2f}<br>'
                    f'Z* = {self.solution.objective_value:.2f}<extra></extra>'
                )
            ))
        
        # Layout
        obj_str = format_objective(self.objective.tolist(), self.sense, self.var_names)
        fig.update_layout(
            title=dict(
                text=title or f"{self.name}<br><sub>{obj_str}</sub>",
                x=0.5
            ),
            xaxis=dict(
                title=self.var_names[0],
                range=[0, x_range[1]],
                zeroline=True,
                zerolinewidth=2,
                zerolinecolor='black',
            ),
            yaxis=dict(
                title=self.var_names[1],
                range=[0, y_range[1]],
                zeroline=True,
                zerolinewidth=2,
                zerolinecolor='black',
                scaleanchor='x',
            ),
            width=width,
            height=height,
            legend=dict(
                yanchor="top",
                y=0.99,
                xanchor="left",
                x=1.02
            ),
            hovermode='closest',
            template='plotly_white'
        )
        
        return fig
    
    def get_formulation_string(self) -> str:
        """Get a formatted string representation of the LP formulation."""
        lines = [
            format_objective(self.objective.tolist(), self.sense, self.var_names),
            "",
            "Subject to:",
        ]
        
        for coeffs, rhs, ctype in self.constraints:
            lines.append(f"  {format_constraint(coeffs, rhs, ctype, self.var_names)}")
        
        lines.append(f"  {self.var_names[0]}, {self.var_names[1]} ≥ 0")
        
        return "\n".join(lines)

