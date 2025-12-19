# API Reference

## Core Interface

### `OR` Class

The main fluent interface for all optimization problems.

```python
from orlearn import OR
```

#### Methods

| Method | Description | Returns |
|--------|-------------|---------|
| `maximize(coeffs, names=None)` | Set maximization objective | `self` |
| `minimize(coeffs, names=None)` | Set minimization objective | `self` |
| `subject_to(coeffs, sense, rhs, name=None)` | Add constraint | `self` |
| `as_binary()` | Make variables binary (0-1) | `self` |
| `as_integer()` | Make variables integer | `self` |
| `solve()` | Solve the problem | `Result` |
| `visualize()` | Get visualization | `plotly.Figure` |

#### Example

```python
result = (OR()
    .maximize([3, 2], names=['x', 'y'])
    .subject_to([1, 1], "<=", 4, "constraint1")
    .as_binary()
    .solve())
```

---

### Network Methods

| Method | Description |
|--------|-------------|
| `network(edges)` | Set up network problem |
| `shortest_path(source, target)` | Find shortest path |
| `max_flow(source, sink)` | Find maximum flow |
| `mst()` | Find minimum spanning tree |

#### Example

```python
result = (OR()
    .network([('A', 'B', 4), ('B', 'C', 3)])
    .shortest_path('A', 'C'))
```

---

### Transportation Methods

| Method | Description |
|--------|-------------|
| `transport(supply, demand)` | Set up transportation problem |
| `costs(matrix)` | Set cost matrix |
| `solve()` | Solve transportation problem |

#### Example

```python
result = (OR()
    .transport(supply=[100, 200], demand=[150, 150])
    .costs([[4, 8], [6, 5]])
    .solve())
```

---

## Result Class

Returned by `solve()` methods.

### Attributes

| Attribute | Type | Description |
|-----------|------|-------------|
| `value` | `float` | Optimal objective value |
| `solution` | `dict` | Variable values |
| `status` | `str` | Solution status |

### Methods

| Method | Description |
|--------|-------------|
| `visualize()` | Get Plotly figure |

---

## Convenience Functions

### `assign(cost_matrix)`

Solve assignment problem directly.

```python
from orlearn import assign

result = assign([[1, 2], [3, 4]])
```

---

## Specialized Classes

### Linear Programming

#### `GraphicalLP`

2-variable LP with graphical visualization.

```python
from orlearn import GraphicalLP

problem = GraphicalLP(
    objective=[3, 2],
    constraints=[([1, 1], 4, '<=')],
    sense='maximize',
    var_names=['x', 'y'],
    verbose=True
)
solution = problem.solve()
fig = problem.visualize()
```

---

### Integer Programming

#### `Knapsack`

0-1 Knapsack with Branch and Bound.

```python
from orlearn.integer_programming import Knapsack

items = [
    ('A', 60, 10),  # (name, value, weight)
    ('B', 100, 20),
]

ks = Knapsack(items, capacity=25, verbose=True)
result = ks.solve()
ks.visualize()  # Tree visualization
ks.visualize_animated()  # Step-by-step animation
```

#### `InteractiveKnapsack`

Manual B&B tree exploration.

```python
from orlearn.integer_programming import InteractiveKnapsack

explorer = InteractiveKnapsack(
    items=items,
    capacity=25,
    strategy='best_first'  # or 'depth_first', 'breadth_first'
)

# Exploration methods
explorer.get_status()                    # Priority queue
explorer.suggest_next()                  # Recommendation
explorer.get_fractional_variables(0)    # Branch options
explorer.branch_on(0, variable='A')     # Manual branch
explorer.step()                          # Auto-step
explorer.show()                          # Visualize
```

---

### Network

#### `ShortestPath`

```python
from orlearn.network import ShortestPath

sp = ShortestPath(edges=[('A', 'B', 4), ('B', 'C', 3)])
result = sp.dijkstra(source='A', target='C')
```

#### `MaxFlow`

```python
from orlearn.network import MaxFlow

mf = MaxFlow(edges=[('S', 'A', 10), ('A', 'T', 5)])
result = mf.ford_fulkerson(source='S', sink='T')
```

#### `MST`

```python
from orlearn.network import MST

mst = MST(edges=[('A', 'B', 4), ('B', 'C', 3)])
result = mst.prim()  # or .kruskal()
```

---

### Transportation

#### `TransportationProblem`

```python
from orlearn.transportation import TransportationProblem

tp = TransportationProblem(
    supply=[100, 200],
    demand=[150, 150],
    costs=[[4, 8], [6, 5]]
)

# Initial solution methods
tp.northwest_corner()
tp.minimum_cost()
tp.vogel()

# Optimal solution
tp.solve(method='optimal')
```

#### `AssignmentProblem`

```python
from orlearn.transportation import AssignmentProblem

ap = AssignmentProblem(costs=[[1, 2], [3, 4]])
result = ap.solve()
```

---

## Visualization

All visualizations use Plotly and return `plotly.graph_objects.Figure`.

```python
# Display in Jupyter
fig = result.visualize()
fig.show()

# Save to file
fig.write_html('output.html')
fig.write_image('output.png')
```

### Customization

```python
fig = result.visualize()
fig.update_layout(
    title='Custom Title',
    width=800,
    height=600
)
```

