#!/usr/bin/env python3
"""
Example: Production Planning with Linear Programming
=====================================================

A furniture company produces chairs and tables.
Each product requires resources and generates profit.
Find the optimal production plan.

This example demonstrates:
- Formulating an LP problem
- Solving with the graphical method
- Visualizing the solution
"""

from orlearn.linear_programming import GraphicalLP

# Problem data
# Each chair: 5 hours wood, 10 hours labor, $45 profit
# Each table: 20 hours wood, 15 hours labor, $80 profit
# Available: 400 hours wood, 450 hours labor

print("=" * 60)
print("Production Planning Problem")
print("=" * 60)

# Create the problem
problem = GraphicalLP(
    objective=[45, 80],  # Profit per chair and table
    constraints=[
        ([5, 20], 400, '<='),   # Wood constraint
        ([10, 15], 450, '<='),  # Labor constraint
    ],
    sense='maximize',
    var_names=['chairs', 'tables'],
    name='Furniture Production',
    verbose=True
)

# Solve
solution = problem.solve()

# Display results
print("\n" + "=" * 60)
print("OPTIMAL SOLUTION")
print("=" * 60)
print(f"Produce {solution.variables['chairs']:.0f} chairs")
print(f"Produce {solution.variables['tables']:.0f} tables")
print(f"Maximum Profit: ${solution.objective_value:.2f}")

# Visualize (uncomment to show)
# fig = problem.visualize()
# fig.show()

print("\nTo see the visualization, uncomment the last two lines and run again.")



