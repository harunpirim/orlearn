"""
Linear Programming Module
=========================

This module provides tools for learning and solving Linear Programming (LP) problems.

Classes
-------
GraphicalLP
    Solve and visualize 2-variable LP problems using the graphical method
SimplexSolver
    Step-by-step simplex algorithm implementation
LPProblem
    General LP problem formulation and solving using PuLP

Key Concepts
------------
Linear Programming is an optimization technique where we seek to maximize or
minimize a linear objective function subject to linear constraints.

Standard Form:
    Maximize (or Minimize): c₁x₁ + c₂x₂ + ... + cₙxₙ
    Subject to:
        a₁₁x₁ + a₁₂x₂ + ... + a₁ₙxₙ ≤ b₁
        a₂₁x₁ + a₂₂x₂ + ... + a₂ₙxₙ ≤ b₂
        ...
        aₘ₁x₁ + aₘ₂x₂ + ... + aₘₙxₙ ≤ bₘ
        x₁, x₂, ..., xₙ ≥ 0

Example
-------
>>> from orlearn.linear_programming import GraphicalLP
>>> problem = GraphicalLP(
...     objective=[3, 2],
...     constraints=[([1, 1], 4, '<='), ([2, 1], 5, '<=')],
...     sense='maximize'
... )
>>> solution = problem.solve()
>>> problem.visualize()  # Shows interactive plot
"""

from orlearn.linear_programming.graphical import GraphicalLP
from orlearn.linear_programming.simplex import SimplexSolver
from orlearn.linear_programming.problem import LPProblem

__all__ = [
    "GraphicalLP",
    "SimplexSolver",
    "LPProblem",
]



