"""
Shortest Path Algorithms
========================

This module implements classic shortest path algorithms with step-by-step
explanations and visualizations.

Algorithms
----------
- Dijkstra's Algorithm: For non-negative edge weights
- Bellman-Ford Algorithm: Handles negative weights, detects negative cycles

Key Concepts
------------
- Distance labels: Best known distance to each node
- Predecessor labels: Previous node on shortest path
- Relaxation: Updating distance if shorter path found
"""

import numpy as np
from typing import Optional, Union
from dataclasses import dataclass
import heapq
import plotly.graph_objects as go

try:
    import networkx as nx
except ImportError:
    nx = None

from orlearn.core.base import ORProblem, Solution


@dataclass
class PathResult:
    """Result of a shortest path computation."""
    source: str
    target: str
    distance: float
    path: list[str]
    distances: dict[str, float]
    predecessors: dict[str, Optional[str]]
    iterations: list[dict]  # Step-by-step history


class ShortestPath(ORProblem):
    """
    Shortest Path problem solver with educational visualizations.
    
    This class implements Dijkstra's and Bellman-Ford algorithms with
    step-by-step explanations ideal for learning.
    
    Parameters
    ----------
    edges : list of tuples
        List of (source, target, weight) tuples
    directed : bool
        If True, graph is directed; otherwise undirected
    verbose : bool
        Print step-by-step progress
    
    Attributes
    ----------
    graph : networkx.Graph or DiGraph
        The network graph
    nodes : list
        List of all nodes
    
    Example
    -------
    >>> edges = [
    ...     ('A', 'B', 4), ('A', 'C', 2),
    ...     ('B', 'C', 1), ('B', 'D', 5),
    ...     ('C', 'D', 8), ('C', 'E', 10),
    ...     ('D', 'E', 2)
    ... ]
    >>> 
    >>> sp = ShortestPath(edges)
    >>> 
    >>> # Find shortest path from A to E
    >>> result = sp.dijkstra('A', 'E')
    >>> print(f"Path: {' -> '.join(result.path)}")
    >>> print(f"Distance: {result.distance}")
    >>> 
    >>> # Visualize
    >>> fig = sp.visualize(highlight_path=result.path)
    >>> fig.show()
    """
    
    def __init__(
        self,
        edges: list[tuple],
        directed: bool = False,
        name: str = "Shortest Path Problem",
        verbose: bool = False
    ):
        super().__init__(name=name, verbose=verbose)
        
        if nx is None:
            raise ImportError("NetworkX is required. Install with: pip install networkx")
        
        self.directed = directed
        self.edges = edges
        
        # Build graph
        if directed:
            self.graph = nx.DiGraph()
        else:
            self.graph = nx.Graph()
        
        for edge in edges:
            if len(edge) == 3:
                u, v, w = edge
            else:
                u, v = edge
                w = 1
            self.graph.add_edge(u, v, weight=w)
        
        self.nodes = list(self.graph.nodes())
        self._last_result: Optional[PathResult] = None
    
    def dijkstra(
        self, 
        source: str, 
        target: Optional[str] = None
    ) -> PathResult:
        """
        Find shortest paths using Dijkstra's algorithm.
        
        Dijkstra's algorithm works by:
        1. Initialize all distances to infinity except source (0)
        2. Use a priority queue to always process the closest unvisited node
        3. For each neighbor, check if going through current node is shorter
        4. Update distances and predecessors if shorter path found
        
        Parameters
        ----------
        source : str
            Starting node
        target : str, optional
            Destination node (if None, finds paths to all nodes)
        
        Returns
        -------
        PathResult
            Object containing path, distance, and algorithm history
        
        Raises
        ------
        ValueError
            If source or target not in graph
        """
        if source not in self.graph:
            raise ValueError(f"Source node '{source}' not in graph")
        if target and target not in self.graph:
            raise ValueError(f"Target node '{target}' not in graph")
        
        self._log(f"\n{'='*60}")
        self._log(f"Dijkstra's Algorithm: {source} → {target or 'all nodes'}")
        self._log(f"{'='*60}")
        
        # Initialize
        distances = {node: float('inf') for node in self.nodes}
        predecessors = {node: None for node in self.nodes}
        distances[source] = 0
        
        # Priority queue: (distance, node)
        pq = [(0, source)]
        visited = set()
        
        iterations = []
        iteration = 0
        
        while pq:
            # Get closest unvisited node
            current_dist, current = heapq.heappop(pq)
            
            if current in visited:
                continue
            
            visited.add(current)
            iteration += 1
            
            self._log(f"\nIteration {iteration}: Processing node '{current}' "
                     f"(distance = {current_dist})")
            
            # Record iteration
            iter_record = {
                'iteration': iteration,
                'current': current,
                'current_distance': current_dist,
                'distances': distances.copy(),
                'visited': visited.copy(),
            }
            iterations.append(iter_record)
            
            # Early termination if target found
            if target and current == target:
                self._log(f"  Target '{target}' reached!")
                break
            
            # Relax edges
            for neighbor in self.graph.neighbors(current):
                if neighbor in visited:
                    continue
                
                edge_weight = self.graph[current][neighbor]['weight']
                new_dist = current_dist + edge_weight
                
                if new_dist < distances[neighbor]:
                    old_dist = distances[neighbor]
                    distances[neighbor] = new_dist
                    predecessors[neighbor] = current
                    heapq.heappush(pq, (new_dist, neighbor))
                    
                    self._log(f"  Relaxed edge ({current} → {neighbor}): "
                             f"{old_dist} → {new_dist}")
        
        # Build path to target
        if target:
            path = self._build_path(predecessors, source, target)
            final_distance = distances[target]
        else:
            path = []
            final_distance = 0
        
        self._log(f"\n--- RESULT ---")
        if target:
            self._log(f"Shortest path: {' → '.join(path)}")
            self._log(f"Distance: {final_distance}")
        else:
            self._log(f"Distances from {source}:")
            for node, dist in distances.items():
                self._log(f"  {node}: {dist}")
        
        result = PathResult(
            source=source,
            target=target or "",
            distance=final_distance,
            path=path,
            distances=distances,
            predecessors=predecessors,
            iterations=iterations
        )
        
        self._last_result = result
        self._is_solved = True
        
        return result
    
    def bellman_ford(
        self, 
        source: str, 
        target: Optional[str] = None
    ) -> PathResult:
        """
        Find shortest paths using Bellman-Ford algorithm.
        
        Bellman-Ford can handle negative edge weights and detect negative cycles.
        It works by relaxing all edges |V|-1 times.
        
        Parameters
        ----------
        source : str
            Starting node
        target : str, optional
            Destination node
        
        Returns
        -------
        PathResult
            Result with path and distances
        
        Raises
        ------
        ValueError
            If negative cycle detected
        """
        self._log(f"\n{'='*60}")
        self._log(f"Bellman-Ford Algorithm: {source} → {target or 'all nodes'}")
        self._log(f"{'='*60}")
        
        n = len(self.nodes)
        distances = {node: float('inf') for node in self.nodes}
        predecessors = {node: None for node in self.nodes}
        distances[source] = 0
        
        iterations = []
        
        # Get all edges
        all_edges = []
        for u, v, data in self.graph.edges(data=True):
            all_edges.append((u, v, data['weight']))
            if not self.directed:
                all_edges.append((v, u, data['weight']))
        
        # Relax all edges n-1 times
        for i in range(n - 1):
            self._log(f"\nIteration {i + 1}:")
            changed = False
            
            for u, v, w in all_edges:
                if distances[u] + w < distances[v]:
                    old = distances[v]
                    distances[v] = distances[u] + w
                    predecessors[v] = u
                    changed = True
                    self._log(f"  Relaxed ({u} → {v}): {old} → {distances[v]}")
            
            iterations.append({
                'iteration': i + 1,
                'distances': distances.copy(),
                'changed': changed
            })
            
            if not changed:
                self._log("  No changes - early termination")
                break
        
        # Check for negative cycles
        for u, v, w in all_edges:
            if distances[u] + w < distances[v]:
                raise ValueError("Graph contains a negative cycle!")
        
        # Build result
        if target:
            path = self._build_path(predecessors, source, target)
            final_distance = distances[target]
        else:
            path = []
            final_distance = 0
        
        result = PathResult(
            source=source,
            target=target or "",
            distance=final_distance,
            path=path,
            distances=distances,
            predecessors=predecessors,
            iterations=iterations
        )
        
        self._last_result = result
        self._is_solved = True
        
        return result
    
    def _build_path(
        self, 
        predecessors: dict, 
        source: str, 
        target: str
    ) -> list[str]:
        """Reconstruct path from predecessors."""
        path = []
        current = target
        
        while current is not None:
            path.append(current)
            current = predecessors[current]
        
        path.reverse()
        
        if path[0] != source:
            return []  # No path exists
        
        return path
    
    def solve(self, source: str = None, target: str = None) -> Solution:
        """Solve using Dijkstra's algorithm."""
        if source is None:
            source = self.nodes[0]
        
        result = self.dijkstra(source, target)
        
        self.solution = Solution(
            status='optimal',
            objective_value=result.distance,
            variables={'path': result.path},
            method='dijkstra',
            details={'result': result}
        )
        
        return self.solution
    
    def visualize(
        self,
        highlight_path: Optional[list[str]] = None,
        show_distances: bool = True,
        layout: str = 'spring',
        width: int = 800,
        height: int = 600
    ) -> go.Figure:
        """
        Create an interactive network visualization.
        
        Parameters
        ----------
        highlight_path : list of str, optional
            Path to highlight in red
        show_distances : bool
            Show edge weights
        layout : str
            Layout algorithm: 'spring', 'circular', 'kamada_kawai'
        width : int
            Figure width
        height : int
            Figure height
        
        Returns
        -------
        plotly.graph_objects.Figure
            Interactive network plot
        """
        # Compute layout
        if layout == 'circular':
            pos = nx.circular_layout(self.graph)
        elif layout == 'kamada_kawai':
            pos = nx.kamada_kawai_layout(self.graph)
        else:
            pos = nx.spring_layout(self.graph, seed=42)
        
        fig = go.Figure()
        
        # Determine which edges are on the highlighted path
        path_edges = set()
        if highlight_path and len(highlight_path) > 1:
            for i in range(len(highlight_path) - 1):
                path_edges.add((highlight_path[i], highlight_path[i+1]))
                if not self.directed:
                    path_edges.add((highlight_path[i+1], highlight_path[i]))
        
        # Draw edges
        for u, v, data in self.graph.edges(data=True):
            x0, y0 = pos[u]
            x1, y1 = pos[v]
            weight = data.get('weight', 1)
            
            is_path_edge = (u, v) in path_edges or (v, u) in path_edges
            color = '#e74c3c' if is_path_edge else '#95a5a6'
            width_edge = 4 if is_path_edge else 2
            
            # Edge line
            fig.add_trace(go.Scatter(
                x=[x0, x1],
                y=[y0, y1],
                mode='lines',
                line=dict(color=color, width=width_edge),
                hoverinfo='skip',
                showlegend=False
            ))
            
            # Edge weight label
            if show_distances:
                mid_x, mid_y = (x0 + x1) / 2, (y0 + y1) / 2
                fig.add_annotation(
                    x=mid_x,
                    y=mid_y,
                    text=str(weight),
                    showarrow=False,
                    font=dict(size=12, color='#2c3e50'),
                    bgcolor='white',
                    borderpad=2
                )
        
        # Draw nodes
        node_x = [pos[node][0] for node in self.nodes]
        node_y = [pos[node][1] for node in self.nodes]
        
        # Determine node colors
        node_colors = []
        for node in self.nodes:
            if highlight_path:
                if node == highlight_path[0]:
                    node_colors.append('#27ae60')  # Start: green
                elif node == highlight_path[-1]:
                    node_colors.append('#e74c3c')  # End: red
                elif node in highlight_path:
                    node_colors.append('#f39c12')  # Path: orange
                else:
                    node_colors.append('#3498db')  # Default: blue
            else:
                node_colors.append('#3498db')
        
        # Node hover text
        hover_texts = []
        for node in self.nodes:
            text = f"<b>{node}</b>"
            if self._last_result and node in self._last_result.distances:
                dist = self._last_result.distances[node]
                text += f"<br>Distance from {self._last_result.source}: {dist}"
            hover_texts.append(text)
        
        fig.add_trace(go.Scatter(
            x=node_x,
            y=node_y,
            mode='markers+text',
            marker=dict(
                size=40,
                color=node_colors,
                line=dict(color='white', width=2)
            ),
            text=self.nodes,
            textposition='middle center',
            textfont=dict(color='white', size=14, family='Arial Black'),
            hovertemplate='%{customdata}<extra></extra>',
            customdata=hover_texts,
            showlegend=False
        ))
        
        # Title
        title = self.name
        if highlight_path:
            path_str = ' → '.join(highlight_path)
            title += f"<br><sub>Path: {path_str}"
            if self._last_result:
                title += f" (Distance: {self._last_result.distance})"
            title += "</sub>"
        
        fig.update_layout(
            title=dict(text=title, x=0.5),
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            width=width,
            height=height,
            template='plotly_white',
            hovermode='closest'
        )
        
        return fig



