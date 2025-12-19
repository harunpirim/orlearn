"""
Maximum Flow Algorithms
=======================

This module implements the Ford-Fulkerson method for finding maximum flow
in a network, with educational step-by-step visualization.

Key Concepts
------------
- Capacity: Maximum flow allowed on an edge
- Flow: Current amount flowing through an edge
- Residual capacity: Remaining capacity (capacity - flow)
- Augmenting path: Path from source to sink with positive residual capacity
- Residual graph: Graph showing residual capacities
"""

import numpy as np
from typing import Optional
from dataclasses import dataclass
from collections import deque
import plotly.graph_objects as go

try:
    import networkx as nx
except ImportError:
    nx = None

from orlearn.core.base import ORProblem, Solution


@dataclass
class FlowResult:
    """Result of a maximum flow computation."""
    max_flow: float
    flows: dict  # Edge -> flow value
    cut_edges: list  # Minimum cut edges
    iterations: list  # Augmenting paths found


class MaxFlow(ORProblem):
    """
    Maximum Flow problem solver using Ford-Fulkerson method.
    
    The Ford-Fulkerson method finds maximum flow by repeatedly:
    1. Finding an augmenting path from source to sink
    2. Computing the bottleneck (minimum residual capacity on path)
    3. Augmenting flow along the path by the bottleneck amount
    4. Updating residual capacities
    
    Parameters
    ----------
    edges : list of tuples
        List of (source, target, capacity) tuples
    source : str
        Source node
    sink : str
        Sink node
    verbose : bool
        Print step-by-step progress
    
    Example
    -------
    >>> edges = [
    ...     ('S', 'A', 10), ('S', 'B', 10),
    ...     ('A', 'B', 2), ('A', 'C', 4), ('A', 'D', 8),
    ...     ('B', 'D', 9),
    ...     ('C', 'T', 10), ('D', 'C', 6), ('D', 'T', 10)
    ... ]
    >>> 
    >>> mf = MaxFlow(edges, source='S', sink='T')
    >>> result = mf.solve()
    >>> print(f"Maximum Flow: {result.max_flow}")
    >>> mf.visualize()
    """
    
    def __init__(
        self,
        edges: list[tuple],
        source: str,
        sink: str,
        name: str = "Maximum Flow Problem",
        verbose: bool = False
    ):
        super().__init__(name=name, verbose=verbose)
        
        if nx is None:
            raise ImportError("NetworkX is required. Install with: pip install networkx")
        
        self.edges = edges
        self.source = source
        self.sink = sink
        
        # Build graph with capacities
        self.graph = nx.DiGraph()
        for u, v, cap in edges:
            self.graph.add_edge(u, v, capacity=cap, flow=0)
        
        self.nodes = list(self.graph.nodes())
        self._result: Optional[FlowResult] = None
    
    def solve(self, method: str = 'edmonds_karp') -> Solution:
        """
        Find maximum flow using Ford-Fulkerson method.
        
        Parameters
        ----------
        method : str
            'bfs' (Edmonds-Karp) or 'dfs' for path finding
        
        Returns
        -------
        Solution
            Solution object with maximum flow value
        """
        self._log(f"\n{'='*60}")
        self._log(f"Maximum Flow: {self.source} → {self.sink}")
        self._log(f"{'='*60}")
        
        # Create residual graph
        residual = {}
        for u, v, data in self.graph.edges(data=True):
            if u not in residual:
                residual[u] = {}
            if v not in residual:
                residual[v] = {}
            residual[u][v] = data['capacity']
            if v not in residual or u not in residual[v]:
                residual[v][u] = 0  # Reverse edge
        
        total_flow = 0
        iterations = []
        iteration = 0
        
        while True:
            # Find augmenting path using BFS
            path, bottleneck = self._find_augmenting_path_bfs(residual)
            
            if path is None:
                self._log("\nNo more augmenting paths found.")
                break
            
            iteration += 1
            path_str = ' → '.join(path)
            self._log(f"\nIteration {iteration}:")
            self._log(f"  Augmenting path: {path_str}")
            self._log(f"  Bottleneck: {bottleneck}")
            
            # Augment flow along path
            for i in range(len(path) - 1):
                u, v = path[i], path[i + 1]
                residual[u][v] -= bottleneck
                residual[v][u] += bottleneck
            
            total_flow += bottleneck
            self._log(f"  Total flow so far: {total_flow}")
            
            iterations.append({
                'iteration': iteration,
                'path': path,
                'bottleneck': bottleneck,
                'total_flow': total_flow
            })
        
        # Extract final flows
        flows = {}
        for u, v, data in self.graph.edges(data=True):
            original_cap = data['capacity']
            remaining = residual[u][v]
            flow = original_cap - remaining
            flows[(u, v)] = max(0, flow)
        
        # Find minimum cut (edges from reachable to non-reachable nodes)
        reachable = self._find_reachable(residual)
        cut_edges = []
        for u, v, data in self.graph.edges(data=True):
            if u in reachable and v not in reachable:
                cut_edges.append((u, v))
        
        self._log(f"\n--- RESULT ---")
        self._log(f"Maximum Flow: {total_flow}")
        self._log(f"Minimum Cut Edges: {cut_edges}")
        self._log(f"\nFinal Flows:")
        for (u, v), f in flows.items():
            if f > 0:
                cap = self.graph[u][v]['capacity']
                self._log(f"  {u} → {v}: {f}/{cap}")
        
        self._result = FlowResult(
            max_flow=total_flow,
            flows=flows,
            cut_edges=cut_edges,
            iterations=iterations
        )
        
        self.solution = Solution(
            status='optimal',
            objective_value=total_flow,
            variables={'flows': flows},
            iterations=iteration,
            method='ford_fulkerson_bfs',
            details={'result': self._result}
        )
        self._is_solved = True
        
        return self.solution
    
    def _find_augmenting_path_bfs(
        self, 
        residual: dict
    ) -> tuple[Optional[list], float]:
        """Find augmenting path using BFS (Edmonds-Karp)."""
        visited = {self.source}
        parent = {self.source: None}
        queue = deque([self.source])
        
        while queue:
            u = queue.popleft()
            
            if u == self.sink:
                # Reconstruct path
                path = []
                current = self.sink
                while current is not None:
                    path.append(current)
                    current = parent[current]
                path.reverse()
                
                # Find bottleneck
                bottleneck = float('inf')
                for i in range(len(path) - 1):
                    bottleneck = min(bottleneck, residual[path[i]][path[i+1]])
                
                return path, bottleneck
            
            for v in residual.get(u, {}):
                if v not in visited and residual[u][v] > 0:
                    visited.add(v)
                    parent[v] = u
                    queue.append(v)
        
        return None, 0
    
    def _find_reachable(self, residual: dict) -> set:
        """Find nodes reachable from source in residual graph."""
        visited = set()
        queue = deque([self.source])
        
        while queue:
            u = queue.popleft()
            if u in visited:
                continue
            visited.add(u)
            
            for v in residual.get(u, {}):
                if v not in visited and residual[u][v] > 0:
                    queue.append(v)
        
        return visited
    
    def visualize(
        self,
        show_flow: bool = True,
        highlight_cut: bool = True,
        width: int = 900,
        height: int = 600
    ) -> go.Figure:
        """
        Visualize the flow network.
        
        Parameters
        ----------
        show_flow : bool
            Show flow values on edges
        highlight_cut : bool
            Highlight minimum cut edges
        width : int
            Figure width
        height : int
            Figure height
        
        Returns
        -------
        plotly.graph_objects.Figure
            Interactive network plot
        """
        if not self._is_solved:
            self.solve()
        
        # Compute layout
        pos = nx.spring_layout(self.graph, seed=42)
        
        fig = go.Figure()
        
        # Draw edges
        for u, v, data in self.graph.edges(data=True):
            x0, y0 = pos[u]
            x1, y1 = pos[v]
            
            capacity = data['capacity']
            flow = self._result.flows.get((u, v), 0)
            
            # Determine edge style
            is_cut = (u, v) in self._result.cut_edges if highlight_cut else False
            is_saturated = flow >= capacity - 0.01
            
            if is_cut:
                color = '#e74c3c'
                width_edge = 4
            elif is_saturated:
                color = '#f39c12'
                width_edge = 3
            elif flow > 0:
                color = '#27ae60'
                width_edge = 2
            else:
                color = '#95a5a6'
                width_edge = 1
            
            # Edge line
            fig.add_trace(go.Scatter(
                x=[x0, x1],
                y=[y0, y1],
                mode='lines',
                line=dict(color=color, width=width_edge),
                hoverinfo='skip',
                showlegend=False
            ))
            
            # Add arrowhead
            dx, dy = x1 - x0, y1 - y0
            length = np.sqrt(dx**2 + dy**2)
            if length > 0:
                # Position arrow near target
                arrow_pos = 0.7
                ax = x0 + arrow_pos * dx
                ay = y0 + arrow_pos * dy
                
                fig.add_annotation(
                    x=ax, y=ay,
                    ax=ax - 0.1 * dx,
                    ay=ay - 0.1 * dy,
                    xref='x', yref='y',
                    axref='x', ayref='y',
                    showarrow=True,
                    arrowhead=2,
                    arrowsize=1.5,
                    arrowwidth=width_edge,
                    arrowcolor=color
                )
            
            # Flow/capacity label
            if show_flow:
                mid_x, mid_y = (x0 + x1) / 2, (y0 + y1) / 2
                label = f"{flow:.0f}/{capacity:.0f}" if flow > 0 else str(int(capacity))
                fig.add_annotation(
                    x=mid_x,
                    y=mid_y,
                    text=label,
                    showarrow=False,
                    font=dict(size=11),
                    bgcolor='white',
                    borderpad=2
                )
        
        # Draw nodes
        node_x = [pos[node][0] for node in self.nodes]
        node_y = [pos[node][1] for node in self.nodes]
        
        node_colors = []
        for node in self.nodes:
            if node == self.source:
                node_colors.append('#27ae60')  # Green for source
            elif node == self.sink:
                node_colors.append('#e74c3c')  # Red for sink
            else:
                node_colors.append('#3498db')
        
        fig.add_trace(go.Scatter(
            x=node_x,
            y=node_y,
            mode='markers+text',
            marker=dict(
                size=45,
                color=node_colors,
                line=dict(color='white', width=2)
            ),
            text=self.nodes,
            textposition='middle center',
            textfont=dict(color='white', size=14, family='Arial Black'),
            hovertemplate='%{text}<extra></extra>',
            showlegend=False
        ))
        
        # Title
        title = f"{self.name}<br><sub>Maximum Flow: {self._result.max_flow}</sub>"
        
        fig.update_layout(
            title=dict(text=title, x=0.5),
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            width=width,
            height=height,
            template='plotly_white'
        )
        
        return fig



