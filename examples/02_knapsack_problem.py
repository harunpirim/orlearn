#!/usr/bin/env python3
"""
Example: 0-1 Knapsack with Branch and Bound
===========================================

You're going camping and can carry a maximum of 15 kg.
Select items to maximize total value.

This example demonstrates:
- The Knapsack problem
- Branch and Bound algorithm with step-by-step explanation
- Visual representation of the search tree
"""

from orlearn.integer_programming import Knapsack

# Items: (name, value, weight)
items = [
    ("Tent", 200, 5),
    ("Sleeping Bag", 150, 3),
    ("Stove", 100, 2),
    ("Food", 180, 4),
    ("Water", 160, 3),
    ("First Aid", 120, 1),
    ("Camera", 80, 2),
    ("Book", 30, 1),
]

capacity = 15  # kg

# Solve with verbose output to see Branch and Bound in action
knapsack = Knapsack(items, capacity=capacity, verbose=True)
result = knapsack.solve()

# Summary
print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
print(f"Optimal Value: ${result['value']}")
print(f"Selected Items: {result['items']}")
print(f"Total Weight: {result['weight']} kg (capacity: {capacity} kg)")
print(f"Nodes Explored: {result['nodes_explored']}")

# Note: For visualization, run this in a Jupyter notebook:
# knapsack.visualize()

