"""
Common Plotting Utilities
=========================

This module provides reusable plotting functions for OR visualizations.
"""

import numpy as np
from typing import Optional
import plotly.graph_objects as go
from plotly.subplots import make_subplots


# Color palette for OR visualizations
OR_COLORS = {
    'primary': '#3498db',      # Blue
    'secondary': '#2ecc71',    # Green
    'accent': '#e74c3c',       # Red
    'warning': '#f39c12',      # Orange
    'info': '#9b59b6',         # Purple
    'muted': '#95a5a6',        # Gray
    'dark': '#2c3e50',         # Dark blue
    'light': '#ecf0f1',        # Light gray
}


def create_network_plot(
    nodes: list[str],
    edges: list[tuple],
    pos: Optional[dict] = None,
    node_colors: Optional[list] = None,
    edge_colors: Optional[list] = None,
    node_sizes: Optional[list] = None,
    edge_widths: Optional[list] = None,
    title: str = "Network Graph",
    show_edge_labels: bool = True,
    width: int = 800,
    height: int = 600
) -> go.Figure:
    """
    Create a network visualization.
    
    Parameters
    ----------
    nodes : list of str
        Node names
    edges : list of tuples
        List of (source, target, weight) or (source, target) tuples
    pos : dict, optional
        Node positions {node: (x, y)}
    node_colors : list, optional
        Colors for each node
    edge_colors : list, optional
        Colors for each edge
    node_sizes : list, optional
        Sizes for each node
    edge_widths : list, optional
        Widths for each edge
    title : str
        Plot title
    show_edge_labels : bool
        Show edge weights
    width : int
        Figure width
    height : int
        Figure height
    
    Returns
    -------
    plotly.graph_objects.Figure
        Interactive network plot
    """
    try:
        import networkx as nx
    except ImportError:
        raise ImportError("NetworkX required for network plots")
    
    # Build graph for layout
    G = nx.Graph()
    G.add_nodes_from(nodes)
    for edge in edges:
        if len(edge) == 3:
            G.add_edge(edge[0], edge[1], weight=edge[2])
        else:
            G.add_edge(edge[0], edge[1])
    
    # Compute layout if not provided
    if pos is None:
        pos = nx.spring_layout(G, seed=42)
    
    fig = go.Figure()
    
    # Draw edges
    for i, edge in enumerate(edges):
        u, v = edge[0], edge[1]
        weight = edge[2] if len(edge) == 3 else None
        
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        
        color = edge_colors[i] if edge_colors else OR_COLORS['muted']
        width_edge = edge_widths[i] if edge_widths else 2
        
        fig.add_trace(go.Scatter(
            x=[x0, x1],
            y=[y0, y1],
            mode='lines',
            line=dict(color=color, width=width_edge),
            hoverinfo='skip',
            showlegend=False
        ))
        
        if show_edge_labels and weight is not None:
            fig.add_annotation(
                x=(x0 + x1) / 2,
                y=(y0 + y1) / 2,
                text=str(weight),
                showarrow=False,
                bgcolor='white',
                font=dict(size=11)
            )
    
    # Draw nodes
    node_x = [pos[n][0] for n in nodes]
    node_y = [pos[n][1] for n in nodes]
    
    colors = node_colors if node_colors else [OR_COLORS['primary']] * len(nodes)
    sizes = node_sizes if node_sizes else [40] * len(nodes)
    
    fig.add_trace(go.Scatter(
        x=node_x,
        y=node_y,
        mode='markers+text',
        marker=dict(
            size=sizes,
            color=colors,
            line=dict(color='white', width=2)
        ),
        text=nodes,
        textposition='middle center',
        textfont=dict(color='white', size=12),
        hovertemplate='%{text}<extra></extra>',
        showlegend=False
    ))
    
    fig.update_layout(
        title=dict(text=title, x=0.5),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        width=width,
        height=height,
        template='plotly_white'
    )
    
    return fig


def create_heatmap(
    data: np.ndarray,
    x_labels: Optional[list] = None,
    y_labels: Optional[list] = None,
    title: str = "Heatmap",
    colorscale: str = 'Blues',
    show_values: bool = True,
    width: int = 600,
    height: int = 500
) -> go.Figure:
    """
    Create a heatmap visualization.
    
    Parameters
    ----------
    data : np.ndarray
        2D data array
    x_labels : list, optional
        X-axis labels
    y_labels : list, optional
        Y-axis labels
    title : str
        Plot title
    colorscale : str
        Plotly colorscale name
    show_values : bool
        Show values in cells
    width : int
        Figure width
    height : int
        Figure height
    
    Returns
    -------
    plotly.graph_objects.Figure
        Interactive heatmap
    """
    text = None
    if show_values:
        text = [[f"{data[i, j]:.1f}" for j in range(data.shape[1])]
                for i in range(data.shape[0])]
    
    fig = go.Figure(go.Heatmap(
        z=data,
        x=x_labels,
        y=y_labels,
        colorscale=colorscale,
        text=text,
        texttemplate="%{text}" if show_values else None,
        hovertemplate="x: %{x}<br>y: %{y}<br>value: %{z:.2f}<extra></extra>"
    ))
    
    fig.update_layout(
        title=dict(text=title, x=0.5),
        width=width,
        height=height,
        template='plotly_white'
    )
    
    return fig


def create_bar_chart(
    categories: list,
    values: list,
    title: str = "Bar Chart",
    x_title: str = "",
    y_title: str = "",
    colors: Optional[list] = None,
    orientation: str = 'v',
    width: int = 600,
    height: int = 400
) -> go.Figure:
    """
    Create a bar chart visualization.
    
    Parameters
    ----------
    categories : list
        Category names
    values : list
        Values for each category
    title : str
        Plot title
    x_title : str
        X-axis title
    y_title : str
        Y-axis title
    colors : list, optional
        Bar colors
    orientation : str
        'v' for vertical, 'h' for horizontal
    width : int
        Figure width
    height : int
        Figure height
    
    Returns
    -------
    plotly.graph_objects.Figure
        Interactive bar chart
    """
    if colors is None:
        colors = [OR_COLORS['primary']] * len(categories)
    
    if orientation == 'h':
        fig = go.Figure(go.Bar(
            x=values,
            y=categories,
            orientation='h',
            marker_color=colors,
            text=[f"{v:.2f}" for v in values],
            textposition='auto'
        ))
    else:
        fig = go.Figure(go.Bar(
            x=categories,
            y=values,
            marker_color=colors,
            text=[f"{v:.2f}" for v in values],
            textposition='auto'
        ))
    
    fig.update_layout(
        title=dict(text=title, x=0.5),
        xaxis_title=x_title,
        yaxis_title=y_title,
        width=width,
        height=height,
        template='plotly_white'
    )
    
    return fig



