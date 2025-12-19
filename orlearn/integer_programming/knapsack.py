"""
Branch and Bound for 0-1 Knapsack
=================================

A clean, educational implementation of the Branch and Bound algorithm
specifically designed to teach how integer programming works.

Features:
- Step-by-step verbose output
- Clean tree visualization  
- Interactive mode for exploring the algorithm manually

The Knapsack Problem
--------------------
Given n items with values and weights, select items to maximize total value
without exceeding the knapsack capacity.

Branch and Bound Strategy
-------------------------
1. RELAX: Allow fractional items (LP relaxation gives upper bound)
2. BRANCH: Pick an item that's fractional → create two subproblems:
   - Include the item (x_i = 1)
   - Exclude the item (x_i = 0)
3. BOUND: Prune branches that can't beat the best known solution
4. REPEAT: Until all branches are explored or pruned
"""

from dataclasses import dataclass, field
from typing import Optional, List, Tuple
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots


@dataclass
class Item:
    """A knapsack item with name, value, and weight."""
    name: str
    value: float
    weight: float
    
    @property
    def ratio(self) -> float:
        """Value-to-weight ratio (efficiency)."""
        return self.value / self.weight if self.weight > 0 else float('inf')
    
    def __repr__(self):
        return f"{self.name}: v={self.value}, w={self.weight}, ratio={self.ratio:.2f}"


@dataclass
class Node:
    """
    A node in the Branch and Bound tree.
    
    Each node represents a partial decision:
    - Some items are fixed to 0 or 1
    - Remaining items are "free" (can be chosen later)
    """
    id: int
    level: int  # Depth in tree (which item we're deciding on)
    fixed: dict = field(default_factory=dict)  # item_name → 0 or 1
    
    # Results (filled after solving LP relaxation)
    upper_bound: Optional[float] = None
    solution: dict = field(default_factory=dict)
    status: str = "pending"  # pending, pruned, infeasible, integer, branched
    
    # Tree structure
    parent_id: int = -1
    branch_item: Optional[str] = None
    branch_decision: Optional[int] = None  # 0 = exclude, 1 = include


class Knapsack:
    """
    Educational Branch and Bound solver for the 0-1 Knapsack problem.
    
    This implementation prioritizes clarity over efficiency.
    Each step is explained to help students understand the algorithm.
    
    Parameters
    ----------
    items : list of tuples
        Each tuple is (name, value, weight)
    capacity : float
        Maximum weight the knapsack can hold
    verbose : bool
        Print step-by-step explanation
    
    Example
    -------
    >>> items = [
    ...     ("A", 60, 10),
    ...     ("B", 100, 20),
    ...     ("C", 120, 30),
    ... ]
    >>> ks = Knapsack(items, capacity=50, verbose=True)
    >>> result = ks.solve()
    """
    
    def __init__(
        self,
        items: list,
        capacity: float,
        verbose: bool = True
    ):
        # Parse items
        self.items = []
        for item in items:
            if isinstance(item, tuple):
                name, value, weight = item
                self.items.append(Item(name, value, weight))
            elif isinstance(item, dict):
                self.items.append(Item(
                    item.get('name', f"item_{len(self.items)}"),
                    item['value'],
                    item['weight']
                ))
            else:
                self.items.append(item)
        
        self.capacity = capacity
        self.verbose = verbose
        self.n = len(self.items)
        
        # Sort items by value/weight ratio (greedy ordering)
        self.items.sort(key=lambda x: x.ratio, reverse=True)
        
        # Branch and Bound state
        self.nodes: List[Node] = []
        self.best_value: float = 0
        self.best_solution: dict = {}
        self._node_counter = 0
        
        # For step-by-step mode
        self._stack: List[int] = []
        self._history: List[dict] = []  # Track each step for animation
        
        self._is_solved = False
    
    def _log(self, msg: str):
        """Print if verbose mode is on."""
        if self.verbose:
            print(msg)
    
    # =========================================================================
    # LP RELAXATION (The "Bound" step)
    # =========================================================================
    
    def _solve_lp_relaxation(self, node: Node) -> Tuple[float, dict]:
        """
        Solve the LP relaxation: allow fractional items.
        
        The greedy algorithm is optimal for the fractional knapsack:
        1. Sort items by value/weight ratio
        2. Take items in order until capacity is reached
        3. Take a fraction of the last item if needed
        
        Returns
        -------
        upper_bound : float
            The LP optimal value (upper bound on integer solution)
        solution : dict
            How much of each item to take (0 to 1)
        """
        remaining_capacity = self.capacity
        total_value = 0.0
        solution = {}
        
        for item in self.items:
            # Skip items already fixed
            if item.name in node.fixed:
                if node.fixed[item.name] == 1:
                    # Item is included
                    remaining_capacity -= item.weight
                    total_value += item.value
                    solution[item.name] = 1
                else:
                    # Item is excluded
                    solution[item.name] = 0
                continue
            
            if remaining_capacity <= 0:
                solution[item.name] = 0
                continue
            
            if item.weight <= remaining_capacity:
                # Take the whole item
                solution[item.name] = 1
                remaining_capacity -= item.weight
                total_value += item.value
            else:
                # Take a fraction (this is the relaxation!)
                fraction = remaining_capacity / item.weight
                solution[item.name] = fraction
                total_value += item.value * fraction
                remaining_capacity = 0
        
        # Check feasibility
        if remaining_capacity < -1e-6:
            return float('-inf'), {}
        
        return total_value, solution
    
    def _find_fractional_item(self, solution: dict) -> Optional[str]:
        """Find an item with a fractional value (not 0 or 1)."""
        for name, value in solution.items():
            if 0.0001 < value < 0.9999:  # Not 0 or 1
                return name
        return None
    
    # =========================================================================
    # MAIN SOLVER
    # =========================================================================
    
    def solve(self) -> dict:
        """
        Solve the knapsack problem using Branch and Bound.
        
        Returns
        -------
        dict
            Dictionary with 'value', 'items', 'weight', 'nodes_explored'
        """
        self._log("\n" + "=" * 70)
        self._log("BRANCH AND BOUND: 0-1 KNAPSACK PROBLEM")
        self._log("=" * 70)
        
        # Print problem info
        self._log(f"\nCapacity: {self.capacity}")
        self._log("\nItems (sorted by value/weight ratio):")
        for item in self.items:
            self._log(f"  {item}")
        
        # Initialize
        self.nodes = []
        self.best_value = 0
        self.best_solution = {item.name: 0 for item in self.items}
        self._node_counter = 0
        self._history = []
        
        # Create root node
        root = Node(id=0, level=0)
        self.nodes.append(root)
        self._node_counter = 1
        
        # Stack for depth-first search (better for finding good solutions early)
        stack = [0]
        
        iteration = 0
        
        while stack:
            iteration += 1
            node_id = stack.pop()
            node = self.nodes[node_id]
            
            self._log(f"\n{'─' * 70}")
            self._log(f"ITERATION {iteration}: Exploring Node {node_id}")
            self._log(f"{'─' * 70}")
            
            if node.fixed:
                self._log(f"Fixed decisions: {node.fixed}")
            
            # Step 1: Solve LP relaxation
            self._log("\n[1] LP RELAXATION (upper bound)")
            upper_bound, solution = self._solve_lp_relaxation(node)
            node.upper_bound = upper_bound
            node.solution = solution
            
            # Record state for animation
            self._history.append({
                'iteration': iteration,
                'node_id': node_id,
                'action': 'explore',
                'nodes': [n.__dict__.copy() for n in self.nodes],
                'best_value': self.best_value
            })
            
            if upper_bound == float('-inf'):
                node.status = "infeasible"
                self._log("    Result: INFEASIBLE (exceeds capacity)")
                continue
            
            self._log(f"    Solution: {self._format_solution(solution)}")
            self._log(f"    Upper Bound: {upper_bound:.2f}")
            
            # Step 2: Check bounding
            self._log("\n[2] BOUNDING CHECK")
            self._log(f"    Best known integer solution: {self.best_value:.2f}")
            
            if upper_bound <= self.best_value:
                node.status = "pruned"
                self._log(f"    PRUNED! Upper bound ({upper_bound:.2f}) ≤ best ({self.best_value:.2f})")
                self._log("    → This branch cannot improve on best solution")
                continue
            else:
                self._log(f"    Continue exploring (upper bound {upper_bound:.2f} > best {self.best_value:.2f})")
            
            # Step 3: Check if integer solution
            self._log("\n[3] INTEGER CHECK")
            fractional_item = self._find_fractional_item(solution)
            
            if fractional_item is None:
                # Integer solution found!
                node.status = "integer"
                integer_value = sum(
                    self.items[i].value * solution[self.items[i].name]
                    for i in range(self.n)
                )
                self._log(f"    ✓ INTEGER SOLUTION FOUND! Value = {integer_value:.2f}")
                
                if integer_value > self.best_value:
                    self.best_value = integer_value
                    self.best_solution = {k: int(v) for k, v in solution.items()}
                    self._log(f"    ★ NEW BEST SOLUTION ★")
                continue
            
            # Step 4: Branch on fractional item
            self._log("\n[4] BRANCHING")
            frac_value = solution[fractional_item]
            self._log(f"    Fractional item: {fractional_item} = {frac_value:.4f}")
            self._log(f"    Creating two branches:")
            
            node.status = "branched"
            
            # Left branch: exclude item (x = 0)
            left_fixed = node.fixed.copy()
            left_fixed[fractional_item] = 0
            left = Node(
                id=self._node_counter,
                level=node.level + 1,
                fixed=left_fixed,
                parent_id=node_id,
                branch_item=fractional_item,
                branch_decision=0
            )
            self.nodes.append(left)
            self._log(f"      Node {self._node_counter}: {fractional_item} = 0 (exclude)")
            self._node_counter += 1
            
            # Right branch: include item (x = 1)
            right_fixed = node.fixed.copy()
            right_fixed[fractional_item] = 1
            right = Node(
                id=self._node_counter,
                level=node.level + 1,
                fixed=right_fixed,
                parent_id=node_id,
                branch_item=fractional_item,
                branch_decision=1
            )
            self.nodes.append(right)
            self._log(f"      Node {self._node_counter}: {fractional_item} = 1 (include)")
            self._node_counter += 1
            
            # Add to stack (right first so left is processed first = depth-first)
            stack.append(left.id)
            stack.append(right.id)
        
        # Final result
        self._log("\n" + "=" * 70)
        self._log("OPTIMAL SOLUTION FOUND")
        self._log("=" * 70)
        
        selected_items = [item for item in self.items if self.best_solution.get(item.name, 0) == 1]
        total_weight = sum(item.weight for item in selected_items)
        
        self._log(f"\nSelected items:")
        for item in selected_items:
            self._log(f"  ✓ {item.name}: value={item.value}, weight={item.weight}")
        
        self._log(f"\nTotal Value: {self.best_value:.0f}")
        self._log(f"Total Weight: {total_weight:.0f} / {self.capacity}")
        self._log(f"Nodes explored: {len(self.nodes)}")
        
        self._is_solved = True
        
        return {
            'value': self.best_value,
            'items': [item.name for item in selected_items],
            'weight': total_weight,
            'solution': self.best_solution,
            'nodes_explored': len(self.nodes)
        }
    
    def _format_solution(self, solution: dict) -> str:
        """Format solution for display."""
        parts = []
        for name, val in solution.items():
            if val == 1:
                parts.append(f"{name}=1")
            elif val == 0:
                parts.append(f"{name}=0")
            else:
                parts.append(f"{name}={val:.3f}")
        return "{" + ", ".join(parts) + "}"
    
    # =========================================================================
    # VISUALIZATION
    # =========================================================================
    
    def visualize(self, width: int = 900, height: int = 600) -> go.Figure:
        """
        Create an interactive visualization of the Branch and Bound tree.
        
        Each node shows:
        - Node ID and status (color-coded)
        - LP upper bound
        - Branching decision on edges
        
        Returns
        -------
        plotly.graph_objects.Figure
        """
        if not self._is_solved:
            self.solve()
        
        # Color scheme
        colors = {
            'pending': '#95a5a6',
            'branched': '#3498db',
            'pruned': '#e74c3c',
            'integer': '#27ae60',
            'infeasible': '#7f8c8d',
        }
        
        # Calculate positions
        positions = self._calculate_tree_positions()
        
        fig = go.Figure()
        
        # === DRAW EDGES ===
        edge_x, edge_y = [], []
        for node in self.nodes:
            if node.parent_id >= 0:
                x0, y0 = positions[node.parent_id]
                x1, y1 = positions[node.id]
                edge_x.extend([x0, x1, None])
                edge_y.extend([y0, y1, None])
        
        fig.add_trace(go.Scatter(
            x=edge_x, y=edge_y,
            mode='lines',
            line=dict(color='#bdc3c7', width=2),
            hoverinfo='skip',
            showlegend=False
        ))
        
        # === DRAW EDGE LABELS ===
        for node in self.nodes:
            if node.parent_id >= 0 and node.branch_item:
                x0, y0 = positions[node.parent_id]
                x1, y1 = positions[node.id]
                
                symbol = "✓" if node.branch_decision == 1 else "✗"
                edge_color = '#27ae60' if node.branch_decision == 1 else '#e74c3c'
                label = f"{node.branch_item}={symbol}"
                
                fig.add_annotation(
                    x=(x0 + x1) / 2,
                    y=(y0 + y1) / 2,
                    text=label,
                    showarrow=False,
                    font=dict(size=11, color=edge_color),
                    bgcolor='rgba(255,255,255,0.9)',
                    borderpad=2
                )
        
        # === DRAW NODES BY STATUS (grouped for clean legend) ===
        for status, color in colors.items():
            # Get nodes with this status
            status_nodes = [n for n in self.nodes if n.status == status]
            if not status_nodes:
                continue
            
            x_coords = []
            y_coords = []
            texts = []
            hovers = []
            sizes = []
            borders = []
            
            for node in status_nodes:
                x, y = positions[node.id]
                x_coords.append(x)
                y_coords.append(y)
                
                # Node label
                if node.upper_bound is not None:
                    texts.append(f"<b>{node.id}</b><br>{node.upper_bound:.0f}")
                else:
                    texts.append(f"<b>{node.id}</b>")
                
                # Hover info
                hover = f"<b>Node {node.id}</b><br>"
                hover += f"Status: {node.status}<br>"
                if node.upper_bound is not None:
                    hover += f"Upper bound: {node.upper_bound:.2f}<br>"
                if node.fixed:
                    fixed_str = ", ".join(f"{k}={v}" for k, v in node.fixed.items())
                    hover += f"Fixed: {fixed_str}"
                hovers.append(hover)
                
                # Highlight optimal solution
                is_optimal = (node.status == 'integer' and 
                             node.upper_bound is not None and 
                             abs(node.upper_bound - self.best_value) < 0.01)
                sizes.append(55 if is_optimal else 45)
                borders.append(4 if is_optimal else 2)
            
            fig.add_trace(go.Scatter(
                x=x_coords,
                y=y_coords,
                mode='markers+text',
                marker=dict(
                    size=sizes,
                    color=color,
                    line=dict(
                        color=['gold' if s > 50 else 'white' for s in sizes],
                        width=borders
                    )
                ),
                text=texts,
                textposition='middle center',
                textfont=dict(color='white', size=10),
                hovertemplate='%{customdata}<extra></extra>',
                customdata=hovers,
                name=status.capitalize(),
                legendgroup=status,
                showlegend=True
            ))
        
        # Layout
        fig.update_layout(
            title=dict(
                text=f"<b>Branch and Bound Tree</b><br>"
                     f"<span style='font-size:12px'>Optimal: {self.best_value:.0f} | "
                     f"Nodes: {len(self.nodes)}</span>",
                x=0.5,
                font=dict(size=16)
            ),
            xaxis=dict(
                showgrid=False, 
                zeroline=False, 
                showticklabels=False,
                range=[min(p[0] for p in positions.values()) - 1.5,
                       max(p[0] for p in positions.values()) + 1.5]
            ),
            yaxis=dict(
                showgrid=False, 
                zeroline=False, 
                showticklabels=False,
                range=[min(p[1] for p in positions.values()) - 0.8,
                       max(p[1] for p in positions.values()) + 0.8]
            ),
            width=width,
            height=height,
            template='plotly_white',
            legend=dict(
                title=dict(text='<b>Node Status</b>', font=dict(size=12)),
                orientation='v',
                yanchor='top',
                y=0.98,
                xanchor='left',
                x=1.02,
                bgcolor='rgba(255,255,255,0.9)',
                bordercolor='#ddd',
                borderwidth=1
            ),
            margin=dict(r=120)
        )
        
        return fig
    
    def visualize_animated(self, width: int = 900, height: int = 600) -> go.Figure:
        """
        Create an animated step-by-step visualization with a slider.
        
        Use the slider to step through the Branch and Bound algorithm
        and see how the tree is constructed iteration by iteration.
        
        Returns
        -------
        plotly.graph_objects.Figure
        """
        if not self._is_solved:
            self.solve()
        
        if not self._history:
            return self.visualize(width, height)
        
        # Colors
        colors = {
            'pending': '#95a5a6',
            'branched': '#3498db',
            'pruned': '#e74c3c',
            'integer': '#27ae60',
            'infeasible': '#7f8c8d',
        }
        
        # Calculate final positions (using all nodes)
        positions = self._calculate_tree_positions()
        
        # Create frames for animation
        frames = []
        
        for step_idx, state in enumerate(self._history):
            nodes_data = state['nodes']
            current_node_id = state['node_id']
            
            # Build traces for this frame
            frame_data = []
            
            # Edges
            edge_x, edge_y = [], []
            for nd in nodes_data:
                nid = nd['id']
                if nd['parent_id'] >= 0 and nid in positions:
                    x0, y0 = positions[nd['parent_id']]
                    x1, y1 = positions[nid]
                    edge_x.extend([x0, x1, None])
                    edge_y.extend([y0, y1, None])
            
            frame_data.append(go.Scatter(
                x=edge_x, y=edge_y,
                mode='lines',
                line=dict(color='#bdc3c7', width=2),
                hoverinfo='skip',
                showlegend=False
            ))
            
            # Nodes
            x_coords, y_coords, node_colors, texts, hovers, sizes, border_colors = [], [], [], [], [], [], []
            
            for nd in nodes_data:
                nid = nd['id']
                if nid not in positions:
                    continue
                    
                x, y = positions[nid]
                x_coords.append(x)
                y_coords.append(y)
                
                status = nd.get('status', 'pending')
                node_colors.append(colors.get(status, '#95a5a6'))
                
                ub = nd.get('upper_bound')
                if ub is not None:
                    texts.append(f"<b>{nid}</b><br>{ub:.0f}")
                else:
                    texts.append(f"<b>{nid}</b>")
                
                hover = f"Node {nid}<br>Status: {status}"
                if ub is not None:
                    hover += f"<br>UB: {ub:.2f}"
                hovers.append(hover)
                
                # Highlight current node being explored
                if nid == current_node_id:
                    sizes.append(60)
                    border_colors.append('#f1c40f')
                else:
                    sizes.append(45)
                    border_colors.append('white')
            
            frame_data.append(go.Scatter(
                x=x_coords, y=y_coords,
                mode='markers+text',
                marker=dict(
                    size=sizes,
                    color=node_colors,
                    line=dict(color=border_colors, width=[4 if c == '#f1c40f' else 2 for c in border_colors])
                ),
                text=texts,
                textposition='middle center',
                textfont=dict(color='white', size=10),
                hovertemplate='%{customdata}<extra></extra>',
                customdata=hovers,
                showlegend=False
            ))
            
            frames.append(go.Frame(
                data=frame_data,
                name=str(step_idx),
                layout=go.Layout(
                    title=dict(
                        text=f"<b>Step {step_idx + 1}: Exploring Node {current_node_id}</b><br>"
                             f"<span style='font-size:12px'>Best so far: {state['best_value']:.0f}</span>"
                    )
                )
            ))
        
        # Create figure with initial frame
        fig = go.Figure(
            data=frames[0].data if frames else [],
            frames=frames
        )
        
        # Add slider
        sliders = [dict(
            active=0,
            yanchor='top',
            xanchor='left',
            currentvalue=dict(
                prefix='Step: ',
                visible=True,
                xanchor='center'
            ),
            pad=dict(b=10, t=50),
            len=0.9,
            x=0.05,
            y=0,
            steps=[
                dict(
                    args=[[str(i)], dict(mode='immediate', frame=dict(duration=0))],
                    label=str(i + 1),
                    method='animate'
                )
                for i in range(len(frames))
            ]
        )]
        
        # Play/Pause buttons
        updatemenus = [dict(
            type='buttons',
            showactive=False,
            y=0,
            x=0.05,
            xanchor='right',
            yanchor='top',
            pad=dict(t=50, r=10),
            buttons=[
                dict(
                    label='▶ Play',
                    method='animate',
                    args=[None, dict(
                        frame=dict(duration=1000, redraw=True),
                        fromcurrent=True,
                        mode='immediate'
                    )]
                ),
                dict(
                    label='⏸ Pause',
                    method='animate',
                    args=[[None], dict(
                        frame=dict(duration=0, redraw=False),
                        mode='immediate'
                    )]
                )
            ]
        )]
        
        fig.update_layout(
            title=dict(
                text=f"<b>Branch and Bound - Step by Step</b>",
                x=0.5,
                font=dict(size=16)
            ),
            xaxis=dict(
                showgrid=False, zeroline=False, showticklabels=False,
                range=[min(p[0] for p in positions.values()) - 1.5,
                       max(p[0] for p in positions.values()) + 1.5]
            ),
            yaxis=dict(
                showgrid=False, zeroline=False, showticklabels=False,
                range=[min(p[1] for p in positions.values()) - 0.8,
                       max(p[1] for p in positions.values()) + 0.8]
            ),
            width=width,
            height=height + 80,
            template='plotly_white',
            sliders=sliders,
            updatemenus=updatemenus
        )
        
        return fig
    
    def _calculate_tree_positions(self) -> dict:
        """Calculate x, y positions for each node in the tree."""
        if not self.nodes:
            return {}
        
        positions = {}
        
        # Build parent-child relationships
        children = {n.id: [] for n in self.nodes}
        for node in self.nodes:
            if node.parent_id >= 0:
                children[node.parent_id].append(node.id)
        
        # Assign positions using recursive layout
        def assign_positions(node_id: int, x: float, y: float, h_space: float):
            positions[node_id] = (x, y)
            child_ids = children.get(node_id, [])
            if not child_ids:
                return
            
            # Spread children evenly
            n_children = len(child_ids)
            child_space = h_space / 2
            
            for i, cid in enumerate(child_ids):
                offset = (i - (n_children - 1) / 2) * child_space
                assign_positions(cid, x + offset, y - 1, child_space)
        
        # Start from root
        max_depth = max(len(n.fixed) for n in self.nodes) if self.nodes else 0
        initial_spread = 2 ** max_depth
        assign_positions(0, 0, 0, initial_spread * 2)
        
        return positions


# =============================================================================
# INTERACTIVE BUILDER (for Jupyter)
# =============================================================================

class InteractiveKnapsack:
    """
    Interactive Branch and Bound explorer for teaching.
    
    Allows students to manually explore the search tree,
    choosing which node AND which variable to branch on.
    
    Parameters
    ----------
    items : list
        List of (name, value, weight) tuples
    capacity : float
        Knapsack capacity
    strategy : str
        Node selection strategy: 'best_first', 'depth_first', 'breadth_first'
    
    Example
    -------
    >>> explorer = InteractiveKnapsack(items, capacity=50, strategy='best_first')
    >>> explorer.show()  # See tree with priority ordering
    >>> explorer.branch_on(0, variable='C')  # Choose which variable to branch on
    """
    
    STRATEGIES = {
        'best_first': 'Best-First (highest upper bound)',
        'depth_first': 'Depth-First (LIFO)',
        'breadth_first': 'Breadth-First (FIFO)',
    }
    
    def __init__(self, items: list, capacity: float, strategy: str = 'best_first'):
        self.ks = Knapsack(items, capacity, verbose=False)
        self.strategy = strategy
        
        # Track exploration order
        self._exploration_order = 0
        
        # Initialize with root node
        root = Node(id=0, level=0)
        self.ks.nodes = [root]
        self.ks._node_counter = 1
        self.ks.best_value = 0
        self.ks.best_solution = {}
        
        # Process root
        ub, sol = self.ks._solve_lp_relaxation(root)
        root.upper_bound = ub
        root.solution = sol
        
        # Check if root is already integer
        frac = self.ks._find_fractional_item(sol)
        if frac is None:
            root.status = 'integer'
            self.ks.best_value = ub
            self.ks.best_solution = {k: int(v) for k, v in sol.items()}
    
    def get_fractional_variables(self, node_id: int) -> List[Tuple[str, float]]:
        """
        Get all fractional variables for a node.
        
        Returns list of (variable_name, fractional_value) tuples,
        sorted by how fractional they are (closest to 0.5 first).
        """
        if node_id >= len(self.ks.nodes):
            return []
        
        node = self.ks.nodes[node_id]
        if not node.solution:
            return []
        
        fractional = []
        for name, value in node.solution.items():
            if 0.0001 < value < 0.9999:
                fractional.append((name, value))
        
        # Sort by how fractional (closest to 0.5 is most fractional)
        fractional.sort(key=lambda x: abs(x[1] - 0.5))
        return fractional
    
    def get_pending_nodes(self) -> List[Tuple[int, float, int]]:
        """
        Get pending nodes with priority information.
        
        Returns list of (node_id, upper_bound, depth) tuples,
        sorted according to the selected strategy.
        """
        pending = []
        for node in self.ks.nodes:
            if node.status in ('pending', ''):
                if node.solution:
                    frac = self.ks._find_fractional_item(node.solution)
                    if frac is not None:
                        if node.upper_bound is not None and node.upper_bound > self.ks.best_value:
                            depth = len(node.fixed)
                            pending.append((node.id, node.upper_bound, depth))
        
        # Sort by strategy
        if self.strategy == 'best_first':
            pending.sort(key=lambda x: -x[1])  # Highest UB first
        elif self.strategy == 'depth_first':
            pending.sort(key=lambda x: (-x[2], -x[1]))  # Deepest first, then best UB
        elif self.strategy == 'breadth_first':
            pending.sort(key=lambda x: (x[2], -x[1]))  # Shallowest first, then best UB
        
        return pending
    
    def branch_on(self, node_id: int, variable: Optional[str] = None) -> str:
        """
        Branch on a specific node, optionally choosing which variable.
        
        Parameters
        ----------
        node_id : int
            Node to branch on
        variable : str, optional
            Variable to branch on. If None, uses the most fractional variable.
        
        Returns
        -------
        str
            Message describing what happened
        """
        if node_id >= len(self.ks.nodes):
            return f"❌ Node {node_id} does not exist."
        
        node = self.ks.nodes[node_id]
        
        # Solve LP if not done
        if node.upper_bound is None:
            ub, sol = self.ks._solve_lp_relaxation(node)
            node.upper_bound = ub
            node.solution = sol
        
        # Check infeasibility
        if node.upper_bound == float('-inf'):
            node.status = 'infeasible'
            return f"❌ Node {node_id}: INFEASIBLE (capacity exceeded)"
        
        # Check bounding
        if node.upper_bound <= self.ks.best_value:
            node.status = 'pruned'
            return f"✂️ Node {node_id}: PRUNED (UB {node.upper_bound:.2f} ≤ best {self.ks.best_value:.2f})"
        
        # Get fractional variables
        frac_vars = self.get_fractional_variables(node_id)
        
        if not frac_vars:
            # Integer solution found!
            node.status = 'integer'
            val = node.upper_bound
            if val > self.ks.best_value:
                self.ks.best_value = val
                self.ks.best_solution = {k: int(v) for k, v in node.solution.items()}
                return f"🎉 Node {node_id}: NEW BEST INTEGER SOLUTION! Value = {val:.0f}"
            return f"✓ Node {node_id}: Integer solution (value {val:.0f}), but not better than best."
        
        # Select variable to branch on
        if variable is None:
            branch_var = frac_vars[0][0]  # Most fractional
        else:
            if variable not in [v[0] for v in frac_vars]:
                return f"❌ Variable '{variable}' is not fractional in node {node_id}. Options: {[v[0] for v in frac_vars]}"
            branch_var = variable
        
        branch_val = node.solution[branch_var]
        
        # Branch!
        node.status = 'branched'
        self._exploration_order += 1
        
        # Create children (exclude first, then include)
        children_info = []
        for decision in [0, 1]:
            child_fixed = node.fixed.copy()
            child_fixed[branch_var] = decision
            
            child = Node(
                id=self.ks._node_counter,
                level=node.level + 1,
                fixed=child_fixed,
                parent_id=node_id,
                branch_item=branch_var,
                branch_decision=decision
            )
            self.ks.nodes.append(child)
            child_id = self.ks._node_counter
            self.ks._node_counter += 1
            
            # Solve child LP
            ub, sol = self.ks._solve_lp_relaxation(child)
            child.upper_bound = ub
            child.solution = sol
            
            # Determine child status
            status_icon = ""
            if ub == float('-inf'):
                child.status = 'infeasible'
                status_icon = "❌ INFEASIBLE"
            elif ub <= self.ks.best_value:
                child.status = 'pruned'
                status_icon = "✂️ PRUNED"
            else:
                frac = self.ks._find_fractional_item(sol)
                if frac is None:
                    child.status = 'integer'
                    if ub > self.ks.best_value:
                        self.ks.best_value = ub
                        self.ks.best_solution = {k: int(v) for k, v in sol.items()}
                        status_icon = "🎉 NEW BEST!"
                    else:
                        status_icon = "✓ integer"
                else:
                    status_icon = f"📋 pending (branch on {frac}?)"
            
            ub_str = f"{ub:.2f}" if ub != float('-inf') else "infeasible"
            decision_str = "INCLUDE" if decision == 1 else "EXCLUDE"
            children_info.append(f"  Node {child_id}: {branch_var}={decision} ({decision_str}) → UB={ub_str} {status_icon}")
        
        msg = f"🌿 Node {node_id}: Branched on {branch_var}={branch_val:.3f}\n"
        msg += "\n".join(children_info)
        
        return msg
    
    def get_status(self) -> str:
        """Get current search status with priority queue."""
        pending = self.get_pending_nodes()
        
        lines = [
            f"━━━ Status ━━━",
            f"Strategy: {self.STRATEGIES.get(self.strategy, self.strategy)}",
            f"Best Solution: {self.ks.best_value:.0f}",
            f"Nodes Created: {len(self.ks.nodes)}",
            "",
            "━━━ Priority Queue ━━━"
        ]
        
        if pending:
            for i, (nid, ub, depth) in enumerate(pending):
                priority_marker = "→ " if i == 0 else "  "
                frac_vars = self.get_fractional_variables(nid)
                frac_str = ", ".join(f"{v}={x:.2f}" for v, x in frac_vars[:2])
                lines.append(f"{priority_marker}Node {nid}: UB={ub:.1f}, depth={depth}, frac=[{frac_str}]")
        else:
            lines.append("  (empty - algorithm complete!)")
        
        return "\n".join(lines)
    
    def suggest_next(self) -> str:
        """Suggest the next node and variable to branch on based on strategy."""
        pending = self.get_pending_nodes()
        if not pending:
            return "✓ Algorithm complete! No more nodes to branch on."
        
        node_id = pending[0][0]
        frac_vars = self.get_fractional_variables(node_id)
        
        if not frac_vars:
            return f"Node {node_id} has no fractional variables."
        
        lines = [
            f"━━━ Suggested Next Step ━━━",
            f"Node: {node_id} (UB={pending[0][1]:.2f})",
            "",
            "Fractional variables (choose one to branch on):"
        ]
        
        for i, (var, val) in enumerate(frac_vars):
            marker = "→ " if i == 0 else "  "
            lines.append(f"{marker}{var} = {val:.4f}")
        
        lines.append("")
        lines.append(f"Command: explorer.branch_on({node_id}, variable='{frac_vars[0][0]}')")
        
        return "\n".join(lines)
    
    def visualize(self) -> go.Figure:
        """Visualize current tree state."""
        self.ks._is_solved = True
        return self.ks.visualize()
    
    def show(self, width: int = 900, height: int = 700) -> go.Figure:
        """
        Display interactive tree with priority information.
        
        Returns
        -------
        go.Figure
            Tree visualization with node details
        """
        # Colors
        colors = {
            'pending': '#f39c12',  # Orange for pending
            'branched': '#3498db',
            'pruned': '#e74c3c',
            'integer': '#27ae60',
            'infeasible': '#95a5a6',
        }
        
        # Calculate positions
        positions = self.ks._calculate_tree_positions()
        if not positions:
            positions = {0: (0, 0)}
        
        fig = go.Figure()
        
        # Draw edges
        edge_x, edge_y = [], []
        for node in self.ks.nodes:
            if node.parent_id >= 0 and node.id in positions and node.parent_id in positions:
                x0, y0 = positions[node.parent_id]
                x1, y1 = positions[node.id]
                edge_x.extend([x0, x1, None])
                edge_y.extend([y0, y1, None])
        
        if edge_x:
            fig.add_trace(go.Scatter(
                x=edge_x, y=edge_y,
                mode='lines',
                line=dict(color='#bdc3c7', width=2),
                hoverinfo='skip',
                showlegend=False
            ))
        
        # Draw edge labels with Include/Exclude
        for node in self.ks.nodes:
            if node.parent_id >= 0 and node.branch_item and node.id in positions:
                x0, y0 = positions[node.parent_id]
                x1, y1 = positions[node.id]
                
                if node.branch_decision == 1:
                    label = f"{node.branch_item}=1"
                    edge_color = '#27ae60'
                else:
                    label = f"{node.branch_item}=0"
                    edge_color = '#e74c3c'
                
                fig.add_annotation(
                    x=(x0 + x1) / 2,
                    y=(y0 + y1) / 2,
                    text=label,
                    showarrow=False,
                    font=dict(size=11, color=edge_color, family='monospace'),
                    bgcolor='rgba(255,255,255,0.9)'
                )
        
        # Get priority queue for numbering
        pending = self.get_pending_nodes()
        pending_priority = {nid: i+1 for i, (nid, _, _) in enumerate(pending)}
        
        # Draw nodes grouped by status
        for status, color in colors.items():
            status_nodes = [n for n in self.ks.nodes if n.status == status or 
                          (status == 'pending' and n.status in ('pending', ''))]
            if not status_nodes:
                continue
            
            x_coords, y_coords, texts, hovers, sizes = [], [], [], [], []
            
            for node in status_nodes:
                if node.id not in positions:
                    continue
                x, y = positions[node.id]
                x_coords.append(x)
                y_coords.append(y)
                
                # Node label with priority
                ub = node.upper_bound
                if node.id in pending_priority:
                    priority = pending_priority[node.id]
                    if ub is not None and ub != float('-inf'):
                        texts.append(f"<b>#{priority}</b><br>N{node.id}<br>{ub:.0f}")
                    else:
                        texts.append(f"<b>#{priority}</b><br>N{node.id}")
                else:
                    if ub is not None and ub != float('-inf'):
                        texts.append(f"<b>N{node.id}</b><br>{ub:.0f}")
                    else:
                        texts.append(f"<b>N{node.id}</b>")
                
                # Detailed hover
                hover = f"<b>Node {node.id}</b><br>"
                hover += f"Status: {node.status or 'pending'}<br>"
                if ub is not None and ub != float('-inf'):
                    hover += f"Upper Bound: {ub:.2f}<br>"
                if node.fixed:
                    fixed_str = ", ".join(f"{k}={v}" for k, v in node.fixed.items())
                    hover += f"Fixed: {fixed_str}<br>"
                
                # Show fractional variables
                frac_vars = self.get_fractional_variables(node.id)
                if frac_vars:
                    hover += "<br><b>Branch options:</b><br>"
                    for var, val in frac_vars[:3]:
                        hover += f"  {var}={val:.3f}<br>"
                
                hovers.append(hover)
                
                # Size based on pending priority
                if node.id in pending_priority and pending_priority[node.id] == 1:
                    sizes.append(60)  # Next to explore
                elif node.id in pending_priority:
                    sizes.append(50)
                else:
                    sizes.append(45)
            
            if x_coords:
                legend_name = status.capitalize()
                if status == 'pending':
                    legend_name = f"Pending ({len([n for n in status_nodes if n.id in pending_priority])})"
                
                fig.add_trace(go.Scatter(
                    x=x_coords, y=y_coords,
                    mode='markers+text',
                    marker=dict(
                        size=sizes,
                        color=color,
                        line=dict(color='white', width=2)
                    ),
                    text=texts,
                    textposition='middle center',
                    textfont=dict(color='white', size=9),
                    hovertemplate='%{customdata}<extra></extra>',
                    customdata=hovers,
                    name=legend_name,
                    showlegend=True
                ))
        
        # Info annotation
        best_val = self.ks.best_value
        info_text = f"<b>Strategy:</b> {self.strategy.replace('_', ' ').title()} | "
        info_text += f"<b>Best:</b> {best_val:.0f} | "
        info_text += f"<b>Nodes:</b> {len(self.ks.nodes)}"
        
        fig.add_annotation(
            x=0.5, y=1.15,
            xref='paper', yref='paper',
            text=info_text,
            showarrow=False,
            font=dict(size=13),
            bgcolor='#ecf0f1',
            borderpad=8
        )
        
        # Update layout
        x_vals = [p[0] for p in positions.values()] if positions else [0]
        y_vals = [p[1] for p in positions.values()] if positions else [0]
        
        fig.update_layout(
            title=dict(
                text="<b>🎯 Branch & Bound Tree</b><br>"
                     "<span style='font-size:11px'>#N = priority in queue | Hover for branch options</span>",
                x=0.5,
                font=dict(size=16)
            ),
            xaxis=dict(
                showgrid=False, zeroline=False, showticklabels=False,
                range=[min(x_vals) - 2, max(x_vals) + 2]
            ),
            yaxis=dict(
                showgrid=False, zeroline=False, showticklabels=False,
                range=[min(y_vals) - 1.2, max(y_vals) + 0.8]
            ),
            width=width,
            height=height,
            template='plotly_white',
            legend=dict(
                title=dict(text='<b>Node Status</b>'),
                orientation='v',
                yanchor='top', y=0.98,
                xanchor='left', x=1.02,
                bgcolor='rgba(255,255,255,0.9)',
                bordercolor='#ddd', borderwidth=1
            ),
            margin=dict(r=150, t=120)
        )
        
        return fig
    
    def step(self, variable: Optional[str] = None) -> str:
        """
        Branch on the next node according to strategy.
        
        Parameters
        ----------
        variable : str, optional
            Variable to branch on. If None, uses most fractional.
        """
        pending = self.get_pending_nodes()
        if not pending:
            return "✓ Complete! No more nodes to branch on."
        
        node_id = pending[0][0]
        return self.branch_on(node_id, variable=variable)
    
    def run_all(self) -> str:
        """Run the entire algorithm to completion."""
        steps = 0
        while self.get_pending_nodes():
            self.step()
            steps += 1
            if steps > 100:
                break
        
        return f"✓ Complete! Best value: {self.ks.best_value:.0f}, Nodes: {len(self.ks.nodes)}"
