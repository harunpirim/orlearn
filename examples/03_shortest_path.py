#!/usr/bin/env python3
"""
Example: Shortest Path Problem
==============================

Find the shortest route between cities in a road network.

This example demonstrates:
- Creating a graph from edges
- Dijkstra's algorithm
- Path visualization
"""

from orlearn.network import ShortestPath

# Road network: (city1, city2, distance in miles)
roads = [
    ('New York', 'Philadelphia', 95),
    ('New York', 'Boston', 215),
    ('Philadelphia', 'Washington', 140),
    ('Philadelphia', 'Pittsburgh', 305),
    ('Boston', 'Albany', 170),
    ('Albany', 'Buffalo', 290),
    ('Washington', 'Charlotte', 390),
    ('Pittsburgh', 'Cleveland', 135),
    ('Pittsburgh', 'Charlotte', 460),
    ('Buffalo', 'Cleveland', 190),
    ('Cleveland', 'Chicago', 345),
    ('Charlotte', 'Atlanta', 245),
    ('Chicago', 'Atlanta', 720),
]

print("=" * 60)
print("Road Trip: Finding the Shortest Route")
print("=" * 60)

# Create the shortest path solver
sp = ShortestPath(edges=roads, name="US Road Network", verbose=True)

# Find shortest path from New York to Atlanta
result = sp.dijkstra(source='New York', target='Atlanta')

# Display results
print("\n" + "=" * 60)
print("SHORTEST ROUTE: New York → Atlanta")
print("=" * 60)
print(f"\nRoute: {' → '.join(result.path)}")
print(f"Total Distance: {result.distance} miles")

# Show distances to all cities from New York
print("\n" + "=" * 60)
print("DISTANCES FROM NEW YORK")
print("=" * 60)
result_all = sp.dijkstra(source='New York')
for city, dist in sorted(result_all.distances.items(), key=lambda x: x[1]):
    print(f"  {city}: {dist} miles")



