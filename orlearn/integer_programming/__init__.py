"""
Integer Programming Module
==========================

This module provides tools for learning and solving Integer Programming (IP)
and Mixed Integer Programming (MIP) problems.

Classes
-------
IntegerProgram
    General integer programming formulation using PuLP
BranchAndBound
    Educational branch and bound algorithm implementation

Key Concepts
------------
Integer Programming extends Linear Programming by requiring some or all
variables to take integer values. This makes problems NP-hard in general.

Types:
- Pure Integer Programming (IP): All variables must be integers
- Mixed Integer Programming (MIP): Some variables are integers, others continuous
- Binary Integer Programming (BIP): Variables can only be 0 or 1

Common Applications:
- Facility location
- Set covering
- Knapsack problems
- Scheduling
- Network design

Example
-------
>>> from orlearn.integer_programming import IntegerProgram
>>> 
>>> # Knapsack problem
>>> prob = IntegerProgram("Knapsack", sense="maximize")
>>> prob.add_binary_variables(["item1", "item2", "item3"])
>>> prob.set_objective({"item1": 60, "item2": 100, "item3": 120})  # Values
>>> prob.add_constraint({"item1": 10, "item2": 20, "item3": 30}, "<=", 50, "Weight")
>>> solution = prob.solve()
"""

from orlearn.integer_programming.integer_program import IntegerProgram
from orlearn.integer_programming.branch_bound import BranchAndBound
from orlearn.integer_programming.knapsack import Knapsack, InteractiveKnapsack

__all__ = [
    "IntegerProgram",
    "BranchAndBound",
    "Knapsack",
    "InteractiveKnapsack",
]

