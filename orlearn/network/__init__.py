"""
Network Optimization Module
===========================

This module provides tools for learning and solving network optimization problems.

Classes
-------
ShortestPath
    Find shortest paths using Dijkstra's and Bellman-Ford algorithms
MaxFlow
    Find maximum flow using Ford-Fulkerson algorithm
MinimumSpanningTree
    Find MST using Prim's and Kruskal's algorithms

Key Concepts
------------
Network optimization involves finding optimal paths, flows, or connections
in graphs/networks. Common applications include:

- Shortest Path: GPS navigation, routing, project scheduling
- Maximum Flow: Network capacity, traffic flow, matching
- Minimum Spanning Tree: Network design, clustering, approximation algorithms

Example
-------
>>> from orlearn.network import ShortestPath
>>> 
>>> edges = [
...     ('A', 'B', 4), ('A', 'C', 2),
...     ('B', 'C', 1), ('B', 'D', 5),
...     ('C', 'D', 8), ('D', 'E', 3)
... ]
>>> 
>>> sp = ShortestPath(edges)
>>> result = sp.dijkstra('A', 'E')
>>> print(f"Shortest distance: {result['distance']}")
>>> sp.visualize(highlight_path=result['path'])
"""

from orlearn.network.shortest_path import ShortestPath
from orlearn.network.max_flow import MaxFlow
from orlearn.network.mst import MinimumSpanningTree

__all__ = [
    "ShortestPath",
    "MaxFlow",
    "MinimumSpanningTree",
]



