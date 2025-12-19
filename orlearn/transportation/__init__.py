"""
Transportation and Assignment Module
=====================================

This module provides tools for solving Transportation and Assignment problems.

Classes
-------
TransportationProblem
    Solve transportation problems with various methods
AssignmentProblem
    Solve assignment problems using Hungarian algorithm

Key Concepts
------------
Transportation Problem:
    - Supply nodes (sources) with available quantities
    - Demand nodes (destinations) with required quantities
    - Shipping costs between each source-destination pair
    - Goal: Minimize total transportation cost while satisfying all constraints

Assignment Problem:
    - Special case of transportation where supply = demand = 1
    - One-to-one matching (e.g., workers to jobs)
    - Goal: Minimize total assignment cost

Methods for Initial Solutions:
    - Northwest Corner Method: Simple but often poor
    - Minimum Cost Method: Better initial solution
    - Vogel's Approximation Method (VAM): Usually best initial solution

Example
-------
>>> from orlearn.transportation import TransportationProblem
>>> 
>>> supply = [300, 400, 500]
>>> demand = [250, 350, 400, 200]
>>> costs = [
...     [3, 1, 7, 4],
...     [2, 6, 5, 9],
...     [8, 3, 3, 2]
... ]
>>> 
>>> tp = TransportationProblem(supply, demand, costs)
>>> solution = tp.solve()
>>> tp.visualize()
"""

from orlearn.transportation.transportation import TransportationProblem
from orlearn.transportation.assignment import AssignmentProblem

__all__ = [
    "TransportationProblem",
    "AssignmentProblem",
]



