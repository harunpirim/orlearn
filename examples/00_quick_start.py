#!/usr/bin/env python3
"""
ORLearn Quick Start Examples
============================

Run this file to see ORLearn in action!

    python examples/00_quick_start.py

"""

print("=" * 70)
print("🎯 ORLearn Quick Start")
print("=" * 70)

# =============================================================================
# Example 1: Linear Programming with Fluent API
# =============================================================================
print("\n📈 Example 1: Linear Programming")
print("-" * 50)

from orlearn import OR

result = (OR()
    .maximize([45, 80], names=['chairs', 'tables'])
    .subject_to([5, 20], "<=", 400, "Wood")
    .subject_to([10, 15], "<=", 450, "Labor")
    .solve())

print(result)
print(f"\n→ Make {result.solution['chairs']:.0f} chairs and {result.solution['tables']:.0f} tables")
print(f"→ Maximum profit: ${result.value:.0f}")

# =============================================================================
# Example 2: Integer Programming (Knapsack)
# =============================================================================
print("\n\n🎒 Example 2: 0-1 Knapsack Problem")
print("-" * 50)

result = (OR()
    .maximize([60, 100, 120], names=['A', 'B', 'C'])
    .subject_to([10, 20, 30], "<=", 50, "Weight")
    .as_binary()
    .solve())

print(result)

# =============================================================================
# Example 3: Shortest Path
# =============================================================================
print("\n\n🗺️ Example 3: Shortest Path")
print("-" * 50)

result = (OR()
    .network([
        ('A', 'B', 4), ('A', 'C', 2),
        ('B', 'C', 1), ('B', 'D', 5),
        ('C', 'D', 8), ('D', 'E', 2)
    ])
    .shortest_path('A', 'E'))

print(f"Path: {' → '.join(result.solution['path'])}")
print(f"Distance: {result.value}")

# =============================================================================
# Example 4: Assignment Problem
# =============================================================================
print("\n\n👥 Example 4: Assignment Problem")
print("-" * 50)

from orlearn import assign

# Cost matrix: rows = workers, cols = tasks
costs = [
    [9, 2, 7, 8],  # Worker 1
    [6, 4, 3, 7],  # Worker 2
    [5, 8, 1, 8],  # Worker 3
    [7, 6, 9, 4]   # Worker 4
]

result = assign(costs)
print(result)

# =============================================================================
# Example 5: Branch and Bound (Educational)
# =============================================================================
print("\n\n🌳 Example 5: Branch and Bound (Knapsack)")
print("-" * 50)

from orlearn.integer_programming import Knapsack

items = [
    ("A", 60, 10),
    ("B", 100, 20),
    ("C", 120, 30),
]

ks = Knapsack(items, capacity=50, verbose=False)
result = ks.solve()

print(f"Optimal value: {result['value']}")
print(f"Selected items: {result['items']}")
print(f"Nodes explored: {result['nodes_explored']}")

# =============================================================================
# Interactive B&B Preview
# =============================================================================
print("\n\n🎮 Interactive Branch and Bound (try in Jupyter!)")
print("-" * 50)

from orlearn.integer_programming import InteractiveKnapsack

explorer = InteractiveKnapsack(
    items=[("A", 40, 4), ("B", 50, 5), ("C", 100, 10)],
    capacity=15,
    strategy='best_first'
)

print(explorer.get_status())
print("\nTo explore interactively, run in Jupyter notebook:")
print("  explorer.show()              # Visualize tree")
print("  explorer.branch_on(0, 'C')   # Branch on variable C")
print("  explorer.step()              # Auto-step")

# =============================================================================
# Done!
# =============================================================================
print("\n" + "=" * 70)
print("✅ All examples completed!")
print("=" * 70)
print("\nNext steps:")
print("  1. Open Jupyter notebooks: jupyter lab notebooks/")
print("  2. Run interactive examples: python examples/01_production_planning.py")
print("  3. Check the README for full documentation")
print()

