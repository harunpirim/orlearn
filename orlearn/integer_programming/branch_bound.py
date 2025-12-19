"""
Branch and Bound Algorithm
==========================

This module provides an educational implementation of the Branch and Bound
algorithm for solving Integer Programming problems.

Key Concepts
------------
- LP Relaxation: Solve the problem ignoring integrality constraints
- Branching: Split the feasible region by adding constraints
- Bounding: Use LP relaxation to bound the optimal integer solution
- Pruning: Eliminate subproblems that cannot contain the optimal solution
- Incumbent: Best integer solution found so far
"""

import numpy as np
from typing import Optional
from dataclasses import dataclass, field
from collections import deque
import plotly.graph_objects as go

try:
    import pulp
except ImportError:
    pulp = None

from orlearn.core.base import ORProblem, Solution


@dataclass
class BBNode:
    """
    Represents a node in the Branch and Bound tree.
    
    Attributes
    ----------
    node_id : int
        Unique identifier for the node
    parent_id : int, optional
        Parent node ID (-1 for root)
    depth : int
        Depth in the tree (0 for root)
    lower_bounds : dict
        Additional lower bounds on variables
    upper_bounds : dict
        Additional upper bounds on variables
    lp_value : float, optional
        LP relaxation objective value
    solution : dict, optional
        LP relaxation solution
    status : str
        'pending', 'solved', 'pruned', 'integer', 'infeasible'
    """
    node_id: int
    parent_id: int = -1
    depth: int = 0
    lower_bounds: dict = field(default_factory=dict)
    upper_bounds: dict = field(default_factory=dict)
    lp_value: Optional[float] = None
    solution: Optional[dict] = None
    status: str = 'pending'
    branch_var: Optional[str] = None
    branch_dir: Optional[str] = None  # 'left' (<=floor) or 'right' (>=ceil)


class BranchAndBound(ORProblem):
    """
    Educational Branch and Bound algorithm implementation.
    
    This class demonstrates how the Branch and Bound algorithm works
    by solving an Integer Programming problem step-by-step.
    
    Parameters
    ----------
    c : list
        Objective function coefficients
    A : list
        Constraint matrix
    b : list
        Right-hand side values
    constraint_types : list
        Type of each constraint: '<=', '>=', or '='
    var_names : list, optional
        Variable names
    sense : str
        'maximize' or 'minimize'
    verbose : bool
        Print detailed progress
    
    Attributes
    ----------
    nodes : list of BBNode
        All nodes in the B&B tree
    incumbent : float
        Best integer solution value found
    incumbent_solution : dict
        Best integer solution found
    
    Example
    -------
    >>> # Simple IP: Maximize 8x + 5y
    >>> # Subject to: x + y <= 6, 9x + 5y <= 45, x,y >= 0, integer
    >>> bb = BranchAndBound(
    ...     c=[8, 5],
    ...     A=[[1, 1], [9, 5]],
    ...     b=[6, 45],
    ...     sense='maximize',
    ...     verbose=True
    ... )
    >>> solution = bb.solve()
    >>> print(f"Optimal: {solution.variables}")
    """
    
    def __init__(
        self,
        c: list,
        A: list,
        b: list,
        constraint_types: Optional[list] = None,
        var_names: Optional[list] = None,
        sense: str = 'maximize',
        name: str = "Branch and Bound",
        verbose: bool = False
    ):
        super().__init__(name=name, verbose=verbose)
        
        if pulp is None:
            raise ImportError("PuLP is required. Install with: pip install pulp")
        
        self.c = np.array(c, dtype=float)
        self.A = np.array(A, dtype=float)
        self.b = np.array(b, dtype=float)
        
        self.n_vars = len(c)
        self.n_constraints = len(b)
        
        self.constraint_types = constraint_types or ['<='] * self.n_constraints
        self.var_names = var_names or [f'x{i+1}' for i in range(self.n_vars)]
        self.sense = sense.lower()
        
        # B&B tracking
        self.nodes: list[BBNode] = []
        self.incumbent: Optional[float] = None
        self.incumbent_solution: Optional[dict] = None
        self._node_counter = 0
    
    def solve(self, max_nodes: int = 1000) -> Solution:
        """
        Solve the IP using Branch and Bound.
        
        Parameters
        ----------
        max_nodes : int
            Maximum number of nodes to explore
        
        Returns
        -------
        Solution
            Solution object with results
        """
        self._log(f"\n{'='*60}")
        self._log(f"Branch and Bound: {self.name}")
        self._log(f"{'='*60}")
        
        # Initialize
        self.nodes = []
        self.incumbent = None
        self.incumbent_solution = None
        self._node_counter = 0
        
        # Create root node
        root = BBNode(node_id=0)
        self.nodes.append(root)
        self._node_counter = 1
        
        # Queue for nodes to explore (LIFO for depth-first)
        queue = deque([0])  # Node IDs
        
        iterations = 0
        
        while queue and iterations < max_nodes:
            # Get next node
            current_id = queue.pop()
            current = self.nodes[current_id]
            
            iterations += 1
            self._log(f"\n--- Node {current_id} (Depth {current.depth}) ---")
            
            # Solve LP relaxation
            lp_value, lp_solution, status = self._solve_lp_relaxation(current)
            current.lp_value = lp_value
            current.solution = lp_solution
            
            if status == 'infeasible':
                current.status = 'infeasible'
                self._log("  Infeasible - pruned")
                continue
            
            self._log(f"  LP Value: {lp_value:.4f}")
            self._log(f"  LP Solution: {lp_solution}")
            
            # Check if we should prune by bound
            if self.incumbent is not None:
                if self.sense == 'maximize' and lp_value <= self.incumbent:
                    current.status = 'pruned'
                    self._log(f"  Pruned by bound (LP={lp_value:.4f} <= incumbent={self.incumbent:.4f})")
                    continue
                elif self.sense == 'minimize' and lp_value >= self.incumbent:
                    current.status = 'pruned'
                    self._log(f"  Pruned by bound (LP={lp_value:.4f} >= incumbent={self.incumbent:.4f})")
                    continue
            
            # Check if solution is integer
            frac_var = self._find_fractional_variable(lp_solution)
            
            if frac_var is None:
                # Integer solution found!
                current.status = 'integer'
                self._log("  INTEGER SOLUTION FOUND!")
                
                if self._is_better(lp_value):
                    self.incumbent = lp_value
                    self.incumbent_solution = lp_solution.copy()
                    self._log(f"  New incumbent: {self.incumbent:.4f}")
                continue
            
            # Branch on fractional variable
            current.status = 'solved'
            frac_value = lp_solution[frac_var]
            self._log(f"  Branching on {frac_var} = {frac_value:.4f}")
            
            # Create child nodes
            floor_val = int(np.floor(frac_value))
            ceil_val = int(np.ceil(frac_value))
            
            # Left child: var <= floor
            left = BBNode(
                node_id=self._node_counter,
                parent_id=current_id,
                depth=current.depth + 1,
                lower_bounds=current.lower_bounds.copy(),
                upper_bounds={**current.upper_bounds, frac_var: floor_val},
                branch_var=frac_var,
                branch_dir='left'
            )
            self.nodes.append(left)
            queue.append(self._node_counter)
            self._node_counter += 1
            
            # Right child: var >= ceil
            right = BBNode(
                node_id=self._node_counter,
                parent_id=current_id,
                depth=current.depth + 1,
                lower_bounds={**current.lower_bounds, frac_var: ceil_val},
                upper_bounds=current.upper_bounds.copy(),
                branch_var=frac_var,
                branch_dir='right'
            )
            self.nodes.append(right)
            queue.append(self._node_counter)
            self._node_counter += 1
            
            self._log(f"  Created nodes {left.node_id} ({frac_var}≤{floor_val}) "
                     f"and {right.node_id} ({frac_var}≥{ceil_val})")
        
        # Build solution
        if self.incumbent is not None:
            self._log(f"\n{'='*60}")
            self._log(f"OPTIMAL INTEGER SOLUTION FOUND")
            self._log(f"Nodes explored: {iterations}")
            self._log(f"Optimal value: {self.incumbent}")
            self._log(f"Solution: {self.incumbent_solution}")
            
            self.solution = Solution(
                status='optimal',
                objective_value=self.incumbent,
                variables=self.incumbent_solution,
                iterations=iterations,
                method='branch_and_bound',
                details={
                    'nodes_explored': len(self.nodes),
                    'tree': self.nodes,
                }
            )
        else:
            self.solution = Solution(
                status='infeasible',
                method='branch_and_bound',
                iterations=iterations
            )
        
        self._is_solved = True
        return self.solution
    
    def _solve_lp_relaxation(
        self, 
        node: BBNode
    ) -> tuple[Optional[float], Optional[dict], str]:
        """Solve LP relaxation for a node."""
        # Create LP problem
        if self.sense == 'maximize':
            prob = pulp.LpProblem("Relaxation", pulp.LpMaximize)
        else:
            prob = pulp.LpProblem("Relaxation", pulp.LpMinimize)
        
        # Variables with bounds
        variables = {}
        for i, name in enumerate(self.var_names):
            lb = node.lower_bounds.get(name, 0)
            ub = node.upper_bounds.get(name, None)
            variables[name] = pulp.LpVariable(name, lowBound=lb, upBound=ub)
        
        # Objective
        prob += pulp.lpSum(
            self.c[i] * variables[name]
            for i, name in enumerate(self.var_names)
        )
        
        # Constraints
        for j in range(self.n_constraints):
            expr = pulp.lpSum(
                self.A[j, i] * variables[name]
                for i, name in enumerate(self.var_names)
            )
            
            if self.constraint_types[j] == '<=':
                prob += expr <= self.b[j]
            elif self.constraint_types[j] == '>=':
                prob += expr >= self.b[j]
            else:
                prob += expr == self.b[j]
        
        # Solve
        status = prob.solve(pulp.PULP_CBC_CMD(msg=0))
        
        if status != pulp.LpStatusOptimal:
            return None, None, 'infeasible'
        
        obj_value = pulp.value(prob.objective)
        solution = {name: var.varValue for name, var in variables.items()}
        
        return obj_value, solution, 'optimal'
    
    def _find_fractional_variable(
        self, 
        solution: dict,
        tol: float = 1e-6
    ) -> Optional[str]:
        """Find a variable with fractional value."""
        for name, value in solution.items():
            if abs(value - round(value)) > tol:
                return name
        return None
    
    def _is_better(self, value: float) -> bool:
        """Check if value is better than incumbent."""
        if self.incumbent is None:
            return True
        if self.sense == 'maximize':
            return value > self.incumbent + 1e-6
        return value < self.incumbent - 1e-6
    
    def visualize(
        self,
        width: int = 1000,
        height: int = 600
    ) -> go.Figure:
        """
        Visualize the Branch and Bound tree.
        
        Returns
        -------
        plotly.graph_objects.Figure
            Interactive tree visualization
        """
        if not self._is_solved:
            self.solve()
        
        # Build tree layout
        levels = {}
        for node in self.nodes:
            if node.depth not in levels:
                levels[node.depth] = []
            levels[node.depth].append(node)
        
        # Assign x positions
        positions = {}
        for depth, nodes in levels.items():
            n = len(nodes)
            for i, node in enumerate(nodes):
                x = (i - (n-1)/2) * (2 ** (max(levels.keys()) - depth))
                positions[node.node_id] = (x, -depth)
        
        # Create figure
        fig = go.Figure()
        
        # Draw edges
        for node in self.nodes:
            if node.parent_id >= 0:
                x0, y0 = positions[node.parent_id]
                x1, y1 = positions[node.node_id]
                
                # Edge label
                label = ""
                if node.branch_var:
                    if node.branch_dir == 'left':
                        label = f"{node.branch_var}≤{node.upper_bounds.get(node.branch_var, '?')}"
                    else:
                        label = f"{node.branch_var}≥{node.lower_bounds.get(node.branch_var, '?')}"
                
                fig.add_trace(go.Scatter(
                    x=[x0, x1],
                    y=[y0, y1],
                    mode='lines',
                    line=dict(color='#95a5a6', width=2),
                    hoverinfo='skip',
                    showlegend=False
                ))
                
                # Edge label
                if label:
                    fig.add_annotation(
                        x=(x0 + x1) / 2,
                        y=(y0 + y1) / 2,
                        text=label,
                        showarrow=False,
                        font=dict(size=10),
                        bgcolor='white'
                    )
        
        # Draw nodes
        colors = {
            'pending': '#3498db',
            'solved': '#2ecc71',
            'pruned': '#e74c3c',
            'integer': '#f39c12',
            'infeasible': '#95a5a6',
        }
        
        for node in self.nodes:
            x, y = positions[node.node_id]
            color = colors.get(node.status, '#3498db')
            
            # Hover text
            hover = f"Node {node.node_id}<br>"
            hover += f"Status: {node.status}<br>"
            if node.lp_value is not None:
                hover += f"LP Value: {node.lp_value:.4f}<br>"
            if node.solution:
                hover += f"Solution: {node.solution}"
            
            fig.add_trace(go.Scatter(
                x=[x],
                y=[y],
                mode='markers+text',
                marker=dict(size=40, color=color, line=dict(color='white', width=2)),
                text=[str(node.node_id)],
                textposition='middle center',
                textfont=dict(color='white', size=12),
                hovertemplate=hover + '<extra></extra>',
                showlegend=False
            ))
        
        # Add legend
        for status, color in colors.items():
            fig.add_trace(go.Scatter(
                x=[None], y=[None],
                mode='markers',
                marker=dict(size=15, color=color),
                name=status.capitalize(),
                showlegend=True
            ))
        
        fig.update_layout(
            title=dict(
                text=f"Branch and Bound Tree - {self.name}",
                x=0.5
            ),
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            width=width,
            height=height,
            template='plotly_white',
            legend=dict(
                orientation='h',
                yanchor='bottom',
                y=1.02,
                xanchor='center',
                x=0.5
            )
        )
        
        return fig



