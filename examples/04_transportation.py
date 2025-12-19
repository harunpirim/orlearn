#!/usr/bin/env python3
"""
Example: Transportation Problem
===============================

A company has warehouses and retail stores.
Find the minimum cost shipping plan.

This example demonstrates:
- Transportation problem formulation
- Different initial solution methods
- Optimal solution finding
"""

from orlearn.transportation import TransportationProblem

# Warehouses (supply)
warehouses = ['Seattle', 'Denver', 'Dallas']
supply = [400, 500, 300]  # units available

# Stores (demand)
stores = ['Chicago', 'New York', 'Miami', 'Phoenix']
demand = [300, 350, 250, 300]  # units required

# Shipping cost per unit ($)
costs = [
    [8, 12, 15, 6],   # From Seattle
    [5, 9, 10, 8],    # From Denver
    [7, 6, 4, 11],    # From Dallas
]

print("=" * 60)
print("Transportation Problem: Warehouse to Store Shipping")
print("=" * 60)

print("\nSupply (Warehouses):")
for w, s in zip(warehouses, supply):
    print(f"  {w}: {s} units")

print("\nDemand (Stores):")
for s, d in zip(stores, demand):
    print(f"  {s}: {d} units")

# Create problem
tp = TransportationProblem(
    supply=supply,
    demand=demand,
    costs=costs,
    source_names=warehouses,
    dest_names=stores,
    name="Distribution Network"
)

# Compare initial solution methods
print("\n" + "=" * 60)
print("COMPARING INITIAL SOLUTION METHODS")
print("=" * 60)

# Northwest Corner
tp1 = TransportationProblem(supply, demand, costs)
tp1.northwest_corner()
nw_cost = sum(sum(tp1.allocation * tp1.costs))
print(f"\nNorthwest Corner Cost: ${nw_cost:.0f}")

# Minimum Cost
tp2 = TransportationProblem(supply, demand, costs)
tp2.minimum_cost()
mc_cost = sum(sum(tp2.allocation * tp2.costs))
print(f"Minimum Cost Method: ${mc_cost:.0f}")

# Vogel's Approximation
tp3 = TransportationProblem(supply, demand, costs)
tp3.vogel()
vam_cost = sum(sum(tp3.allocation * tp3.costs))
print(f"Vogel's Approximation: ${vam_cost:.0f}")

# Optimal Solution
print("\n" + "=" * 60)
print("OPTIMAL SOLUTION")
print("=" * 60)

tp_optimal = TransportationProblem(
    supply, demand, costs,
    source_names=warehouses,
    dest_names=stores
)
solution = tp_optimal.solve(method='optimal')
tp_optimal.print_solution()



