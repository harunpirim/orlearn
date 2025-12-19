"""
Minimum Spanning Tree Algorithms
================================

This module implements classic MST algorithms with educational visualizations.

Algorithms
----------
- Prim's Algorithm: Grows MST from a starting node
- Kruskal's Algorithm: Builds MST by adding edges in order of weight

Key Concepts
------------
- Spanning Tree: A tree that connects all vertices
- Minimum Spanning Tree: Spanning tree with minimum total edge weight
- Cut Property: Minimum edge crossing any cut is in MST
"""

import numpy as np
from typing import Optional
from dataclasses import dataclass
import plotly.graph_objects as go

try:
    import networkx as nx
except ImportError:
    nx = None

from orlearn.core.base import ORProblem, Solution


@dataclass
class MSTResult:
    """Result of MST computation."""
    total_weight: float
    edges: list[tuple]
    algorithm: str
    iterations: list[dict]


class MinimumSpanningTree(ORProblem):
    """
    Minimum Spanning Tree solver with educational visualizations.
    
    This class implements Prim's and Kruskal's algorithms with
    step-by-step explanations.
    
    Parameters
    ----------
    edges : list of tuples
        List of (node1, node2, weight) tuples
    verbose : bool
        Print step-by-step progress
    
    Example
    -------
    >>> edges = [
    ...     ('A', 'B', 4), ('A', 'C', 2),
    ...     ('B', 'C', 1), ('B', 'D', 5),
    ...     ('C', 'D', 8), ('C', 'E', 10),
    ...     ('D', 'E', 2), ('D', 'F', 6),
    ...     ('E', 'F', 3)
    ... ]
    >>> 
    >>> mst = MinimumSpanningTree(edges)
    >>> result = mst.prim('A')
    >>> print(f"MST Weight: {result.total_weight}")
    >>> print(f"MST Edges: {result.edges}")
    >>> mst.visualize()
    """
    
    def __init__(
        self,
        edges: list[tuple],
        name: str = "Minimum Spanning Tree",
        verbose: bool = False
    ):
        super().__init__(name=name, verbose=verbose)
        
        if nx is None:
            raise ImportError("NetworkX is required. Install with: pip install networkx")
        
        self.edges = edges
        
        # Build undirected graph
        self.graph = nx.Graph()
        for edge in edges:
            if len(edge) == 3:
                u, v, w = edge
            else:
                u, v = edge
                w = 1
            self.graph.add_edge(u, v, weight=w)
        
        self.nodes = list(self.graph.nodes())
        self._result: Optional[MSTResult] = None
    
    def prim(self, start: Optional[str] = None) -> MSTResult:
        """
        Find MST using Prim's algorithm.
        
        Prim's algorithm grows the MST from a starting node by repeatedly
        adding the minimum weight edge that connects a tree node to a non-tree node.
        
        Parameters
        ----------
        start : str, optional
            Starting node (default: first node)
        
        Returns
        -------
        MSTResult
            Result with MST edges and total weight
        """
        if start is None:
            start = self.nodes[0]
        
        self._log(f"\n{'='*60}")
        self._log(f"Prim's Algorithm starting from '{start}'")
        self._log(f"{'='*60}")
        
        import heapq
        
        # Initialize
        in_tree = {start}
        mst_edges = []
        total_weight = 0
        iterations = []
        
        # Priority queue: (weight, u, v) for edges from tree
        pq = []
        for neighbor in self.graph.neighbors(start):
            weight = self.graph[start][neighbor]['weight']
            heapq.heappush(pq, (weight, start, neighbor))
        
        iteration = 0
        
        while pq and len(in_tree) < len(self.nodes):
            weight, u, v = heapq.heappop(pq)
            
            if v in in_tree:
                continue
            
            iteration += 1
            in_tree.add(v)
            mst_edges.append((u, v, weight))
            total_weight += weight
            
            self._log(f"\nIteration {iteration}:")
            self._log(f"  Add edge ({u}, {v}) with weight {weight}")
            self._log(f"  Nodes in tree: {in_tree}")
            self._log(f"  Total weight so far: {total_weight}")
            
            iterations.append({
                'iteration': iteration,
                'edge': (u, v, weight),
                'in_tree': in_tree.copy(),
                'total_weight': total_weight
            })
            
            # Add edges from new node
            for neighbor in self.graph.neighbors(v):
                if neighbor not in in_tree:
                    edge_weight = self.graph[v][neighbor]['weight']
                    heapq.heappush(pq, (edge_weight, v, neighbor))
        
        self._log(f"\n--- RESULT ---")
        self._log(f"MST Total Weight: {total_weight}")
        self._log(f"MST Edges: {mst_edges}")
        
        self._result = MSTResult(
            total_weight=total_weight,
            edges=mst_edges,
            algorithm='prim',
            iterations=iterations
        )
        
        self._is_solved = True
        return self._result
    
    def kruskal(self) -> MSTResult:
        """
        Find MST using Kruskal's algorithm.
        
        Kruskal's algorithm sorts all edges by weight and adds them
        to the MST if they don't create a cycle (using Union-Find).
        
        Returns
        -------
        MSTResult
            Result with MST edges and total weight
        """
        self._log(f"\n{'='*60}")
        self._log(f"Kruskal's Algorithm")
        self._log(f"{'='*60}")
        
        # Sort edges by weight
        sorted_edges = sorted(
            [(u, v, self.graph[u][v]['weight']) for u, v in self.graph.edges()],
            key=lambda x: x[2]
        )
        
        self._log(f"\nSorted edges: {sorted_edges}")
        
        # Union-Find data structure
        parent = {node: node for node in self.nodes}
        rank = {node: 0 for node in self.nodes}
        
        def find(x):
            if parent[x] != x:
                parent[x] = find(parent[x])
            return parent[x]
        
        def union(x, y):
            px, py = find(x), find(y)
            if px == py:
                return False
            if rank[px] < rank[py]:
                px, py = py, px
            parent[py] = px
            if rank[px] == rank[py]:
                rank[px] += 1
            return True
        
        mst_edges = []
        total_weight = 0
        iterations = []
        iteration = 0
        
        for u, v, weight in sorted_edges:
            iteration += 1
            
            if union(u, v):
                mst_edges.append((u, v, weight))
                total_weight += weight
                
                self._log(f"\nIteration {iteration}:")
                self._log(f"  Consider edge ({u}, {v}) weight {weight}")
                self._log(f"  ADDED to MST (no cycle)")
                self._log(f"  Total weight so far: {total_weight}")
                
                iterations.append({
                    'iteration': iteration,
                    'edge': (u, v, weight),
                    'added': True,
                    'total_weight': total_weight
                })
                
                if len(mst_edges) == len(self.nodes) - 1:
                    break
            else:
                self._log(f"\nIteration {iteration}:")
                self._log(f"  Consider edge ({u}, {v}) weight {weight}")
                self._log(f"  REJECTED (would create cycle)")
                
                iterations.append({
                    'iteration': iteration,
                    'edge': (u, v, weight),
                    'added': False,
                    'total_weight': total_weight
                })
        
        self._log(f"\n--- RESULT ---")
        self._log(f"MST Total Weight: {total_weight}")
        self._log(f"MST Edges: {mst_edges}")
        
        self._result = MSTResult(
            total_weight=total_weight,
            edges=mst_edges,
            algorithm='kruskal',
            iterations=iterations
        )
        
        self._is_solved = True
        return self._result
    
    def solve(self, method: str = 'prim') -> Solution:
        """Solve using specified method."""
        if method == 'kruskal':
            result = self.kruskal()
        else:
            result = self.prim()
        
        self.solution = Solution(
            status='optimal',
            objective_value=result.total_weight,
            variables={'edges': result.edges},
            method=method,
            details={'result': result}
        )
        
        return self.solution
    
    def visualize(
        self,
        show_non_mst: bool = True,
        width: int = 800,
        height: int = 600
    ) -> go.Figure:
        """
        Visualize the graph and MST.
        
        Parameters
        ----------
        show_non_mst : bool
            Show non-MST edges (grayed out)
        width : int
            Figure width
        height : int
            Figure height
        
        Returns
        -------
        plotly.graph_objects.Figure
            Interactive visualization
        """
        if not self._is_solved:
            self.prim()
        
        pos = nx.spring_layout(self.graph, seed=42)
        
        fig = go.Figure()
        
        # Get MST edges as set
        mst_edge_set = set()
        for u, v, w in self._result.edges:
            mst_edge_set.add((u, v))
            mst_edge_set.add((v, u))
        
        # Draw non-MST edges first (background)
        if show_non_mst:
            for u, v in self.graph.edges():
                if (u, v) not in mst_edge_set:
                    x0, y0 = pos[u]
                    x1, y1 = pos[v]
                    weight = self.graph[u][v]['weight']
                    
                    fig.add_trace(go.Scatter(
                        x=[x0, x1],
                        y=[y0, y1],
                        mode='lines',
                        line=dict(color='#ddd', width=1, dash='dash'),
                        hoverinfo='skip',
                        showlegend=False
                    ))
        
        # Draw MST edges
        for u, v, weight in self._result.edges:
            x0, y0 = pos[u]
            x1, y1 = pos[v]
            
            fig.add_trace(go.Scatter(
                x=[x0, x1],
                y=[y0, y1],
                mode='lines',
                line=dict(color='#27ae60', width=4),
                hoverinfo='skip',
                showlegend=False
            ))
            
            # Weight label
            mid_x, mid_y = (x0 + x1) / 2, (y0 + y1) / 2
            fig.add_annotation(
                x=mid_x,
                y=mid_y,
                text=str(weight),
                showarrow=False,
                font=dict(size=12, color='#27ae60'),
                bgcolor='white',
                borderpad=2
            )
        
        # Draw nodes
        node_x = [pos[node][0] for node in self.nodes]
        node_y = [pos[node][1] for node in self.nodes]
        
        fig.add_trace(go.Scatter(
            x=node_x,
            y=node_y,
            mode='markers+text',
            marker=dict(
                size=40,
                color='#3498db',
                line=dict(color='white', width=2)
            ),
            text=self.nodes,
            textposition='middle center',
            textfont=dict(color='white', size=14, family='Arial Black'),
            hovertemplate='%{text}<extra></extra>',
            showlegend=False
        ))
        
        title = (f"{self.name} ({self._result.algorithm.capitalize()})"
                f"<br><sub>Total Weight: {self._result.total_weight}</sub>")
        
        fig.update_layout(
            title=dict(text=title, x=0.5),
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            width=width,
            height=height,
            template='plotly_white'
        )
        
        return fig



