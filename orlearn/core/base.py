"""
Base classes for Operations Research problems.

This module provides abstract base classes that all OR problem types inherit from,
ensuring a consistent interface across the package.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional
import plotly.graph_objects as go


@dataclass
class Solution:
    """
    Container for optimization solution results.
    
    Attributes
    ----------
    status : str
        Solution status: 'optimal', 'infeasible', 'unbounded', or 'error'
    objective_value : float, optional
        The optimal objective function value
    variables : dict
        Dictionary mapping variable names to their optimal values
    iterations : int
        Number of iterations/steps taken to solve
    solve_time : float
        Time taken to solve (in seconds)
    method : str
        Method/algorithm used to solve
    details : dict
        Additional solution details (algorithm-specific)
    
    Example
    -------
    >>> solution = Solution(
    ...     status='optimal',
    ...     objective_value=15.5,
    ...     variables={'x': 3.0, 'y': 2.5},
    ...     method='simplex'
    ... )
    >>> print(f"Optimal value: {solution.objective_value}")
    Optimal value: 15.5
    """
    status: str
    objective_value: Optional[float] = None
    variables: dict = field(default_factory=dict)
    iterations: int = 0
    solve_time: float = 0.0
    method: str = ""
    details: dict = field(default_factory=dict)
    
    def is_optimal(self) -> bool:
        """Check if the solution is optimal."""
        return self.status == 'optimal'
    
    def is_feasible(self) -> bool:
        """Check if a feasible solution was found."""
        return self.status in ['optimal', 'feasible']
    
    def __repr__(self) -> str:
        if self.is_optimal():
            return (f"Solution(status='{self.status}', "
                    f"objective={self.objective_value}, "
                    f"variables={self.variables})")
        return f"Solution(status='{self.status}')"


class ORProblem(ABC):
    """
    Abstract base class for all Operations Research problems.
    
    This class defines the common interface that all OR problem types
    must implement, ensuring consistency across the package.
    
    All subclasses must implement:
    - solve(): Find the optimal solution
    - visualize(): Create an interactive visualization
    - explain(): Provide educational explanation
    
    Attributes
    ----------
    name : str
        Name/description of the problem
    solution : Solution, optional
        The solution after solve() is called
    verbose : bool
        Whether to print step-by-step progress
    
    Example
    -------
    This is an abstract class. See concrete implementations:
    - GraphicalLP for 2D linear programming
    - ShortestPath for shortest path problems
    - TransportationProblem for transportation problems
    """
    
    def __init__(self, name: str = "OR Problem", verbose: bool = False):
        """
        Initialize the OR problem.
        
        Parameters
        ----------
        name : str
            Name or description of the problem
        verbose : bool
            If True, print step-by-step progress during solving
        """
        self.name = name
        self.verbose = verbose
        self.solution: Optional[Solution] = None
        self._is_solved = False
    
    @abstractmethod
    def solve(self, **kwargs) -> Solution:
        """
        Solve the optimization problem.
        
        Returns
        -------
        Solution
            A Solution object containing the results
        """
        pass
    
    @abstractmethod
    def visualize(self, **kwargs) -> go.Figure:
        """
        Create an interactive Plotly visualization of the problem.
        
        Returns
        -------
        plotly.graph_objects.Figure
            An interactive Plotly figure
        """
        pass
    
    def explain(self) -> str:
        """
        Provide an educational explanation of the problem and solution.
        
        Returns
        -------
        str
            A formatted string explaining the problem, method, and solution
        """
        explanation = [
            f"{'='*60}",
            f"Problem: {self.name}",
            f"{'='*60}",
        ]
        
        if self._is_solved and self.solution:
            explanation.extend([
                f"\nSolution Status: {self.solution.status}",
                f"Method Used: {self.solution.method}",
                f"Iterations: {self.solution.iterations}",
            ])
            
            if self.solution.is_optimal():
                explanation.extend([
                    f"\nOptimal Objective Value: {self.solution.objective_value}",
                    "\nOptimal Variable Values:",
                ])
                for var, val in self.solution.variables.items():
                    explanation.append(f"  {var} = {val}")
        else:
            explanation.append("\nProblem has not been solved yet. Call solve() first.")
        
        explanation.append(f"\n{'='*60}")
        return "\n".join(explanation)
    
    def _log(self, message: str) -> None:
        """Print message if verbose mode is enabled."""
        if self.verbose:
            print(message)
    
    def summary(self) -> dict[str, Any]:
        """
        Get a summary dictionary of the problem and solution.
        
        Returns
        -------
        dict
            Summary information about the problem
        """
        summary = {
            "name": self.name,
            "is_solved": self._is_solved,
        }
        
        if self._is_solved and self.solution:
            summary.update({
                "status": self.solution.status,
                "objective_value": self.solution.objective_value,
                "variables": self.solution.variables,
                "method": self.solution.method,
                "iterations": self.solution.iterations,
            })
        
        return summary



