"""
ORLearn - Operations Research Learning Package
==============================================

An educational Python package for learning Operations Research concepts
through clear explanations, step-by-step examples, and interactive visualizations.

Fluent API
----------
The package provides a clean, chainable interface centered around 4 concepts:

- **define** - Set objective (maximize/minimize)
- **constrain** - Add constraints with subject_to()
- **solve** - Find the optimal solution
- **visualize** - See the results

Quick Start
-----------
>>> from orlearn import OR
>>> 
>>> result = (OR()
...     .maximize([3, 2])
...     .subject_to([1, 1], "<=", 4)
...     .subject_to([2, 1], "<=", 5)
...     .solve())
>>> 
>>> print(result)
✓ Optimal: 11.0000
  {'x1': 1.0, 'x2': 3.0}

Modules
-------
linear_programming
    LP with graphical method, simplex algorithm
integer_programming  
    IP/MIP with branch and bound
network
    Shortest path, max flow, minimum spanning tree
transportation
    Transportation and assignment problems
"""

__version__ = "0.1.0"
__author__ = "Your Name"

# Clean fluent API (primary interface)
from orlearn.api import OR, Result, lp, ip, network, transport, assign

# Full module access for advanced users
from orlearn.linear_programming import GraphicalLP, SimplexSolver, LPProblem
from orlearn.integer_programming import BranchAndBound, IntegerProgram
from orlearn.network import ShortestPath, MaxFlow, MinimumSpanningTree
from orlearn.transportation import TransportationProblem, AssignmentProblem

__all__ = [
    # Version
    "__version__",
    "__author__",
    
    # Fluent API (recommended)
    "OR",
    "Result",
    "lp",
    "ip", 
    "network",
    "transport",
    "assign",
    
    # Full classes (advanced)
    "GraphicalLP",
    "SimplexSolver",
    "LPProblem",
    "BranchAndBound",
    "IntegerProgram",
    "ShortestPath",
    "MaxFlow",
    "MinimumSpanningTree",
    "TransportationProblem",
    "AssignmentProblem",
]
