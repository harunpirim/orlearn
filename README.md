# ORLearn

<p align="center">
  <img src="https://img.shields.io/badge/python-3.9+-blue.svg" alt="Python 3.9+"/>
  <img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="MIT License"/>
  <img src="https://img.shields.io/badge/status-educational-green.svg" alt="Educational"/>
</p>

<p align="center">
  <strong>An educational Python package for learning Operations Research through a clean, expressive interface and interactive visualizations.</strong>
</p>

<p align="center">
  <a href="#installation">Installation</a> •
  <a href="#quick-start">Quick Start</a> •
  <a href="#topics-covered">Topics</a> •
  <a href="#interactive-learning">Interactive Learning</a> •
  <a href="#api-reference">API Reference</a>
</p>

---

## ✨ Features

- **🎯 Clean API** - Fluent, chainable interface inspired by tidyverse grammar
- **📊 Interactive Visualizations** - Plotly-powered graphs and trees
- **📚 Educational Focus** - Step-by-step explanations and verbose output
- **🔧 Free Solvers** - Uses SciPy and PuLP (CBC) - no commercial licenses needed
- **📓 Jupyter Ready** - Works seamlessly in notebooks with interactive widgets

---

## Installation

### From PyPI (recommended)

```bash
pip install orlearn
```

### From Source

```bash
git clone https://github.com/yourusername/orlearn.git
cd orlearn
pip install -e .
```

### With Development Dependencies

```bash
pip install -e ".[dev]"
```

### With Jupyter Support

```bash
pip install -e ".[notebooks]"
```

---

## Quick Start

The package is built around a simple, chainable interface:

```python
from orlearn import OR

# Define → Constrain → Solve
result = (OR()
    .maximize([3, 2])
    .subject_to([1, 1], "<=", 4)
    .subject_to([2, 1], "<=", 5)
    .solve())

print(result)
# ✓ Optimal: 11.0000
#   x1 = 1.0000
#   x2 = 3.0000
```

---

## The ORLearn Grammar

The package is centered around **4 main concepts**, creating an expressive grammar for optimization:

| Step | Method | Description |
|------|--------|-------------|
| **Define** | `.maximize()` / `.minimize()` | Set the objective function |
| **Constrain** | `.subject_to()` | Add constraints |
| **Solve** | `.solve()` | Find optimal solution |
| **Visualize** | `.visualize()` | See interactive plots |

---

## Topics Covered

| Module | Topics | Methods |
|--------|--------|---------|
| **Linear Programming** | Graphical method, Simplex | `OR().maximize()`, `OR().minimize()` |
| **Integer Programming** | Branch & Bound, Binary variables | `.as_binary()`, `.as_integer()` |
| **Network Optimization** | Shortest path, Max flow, MST | `.network().shortest_path()` |
| **Transportation** | Transportation problem | `.transport().costs()` |
| **Assignment** | Assignment problem | `assign()` |

---

## Examples

### 📈 Linear Programming

```python
from orlearn import OR

# Production planning: maximize profit
result = (OR()
    .maximize([45, 80], names=['chairs', 'tables'])
    .subject_to([5, 20], "<=", 400, "Wood")    # Wood constraint
    .subject_to([10, 15], "<=", 450, "Labor")  # Labor constraint
    .solve())

print(f"Make {result.solution['chairs']:.0f} chairs")
print(f"Make {result.solution['tables']:.0f} tables")
print(f"Profit: ${result.value:.0f}")

# Visualize the feasible region (2D problems only)
result.visualize()
```

### 🎒 Integer Programming (Knapsack)

```python
from orlearn import OR

# 0-1 Knapsack: select items to maximize value
result = (OR()
    .maximize([60, 100, 120])       # Item values
    .subject_to([10, 20, 30], "<=", 50)  # Weight limit
    .as_binary()
    .solve())

print(result)
# ✓ Optimal: 220.0000
#   x1 = 1, x2 = 1, x3 = 0
```

### 🌳 Branch and Bound (Educational)

```python
from orlearn.integer_programming import Knapsack

# Solve knapsack with verbose step-by-step output
items = [
    ("Laptop", 500, 3),     # (name, value, weight)
    ("Camera", 200, 1),
    ("Books", 100, 2),
    ("Clothes", 150, 2),
]

ks = Knapsack(items, capacity=5, verbose=True)
result = ks.solve()

# Visualize the Branch and Bound tree
ks.visualize()

# Or watch it build step-by-step
ks.visualize_animated()
```

### 🗺️ Network: Shortest Path

```python
from orlearn import OR

# Find shortest route
result = (OR()
    .network([
        ('A', 'B', 4), ('A', 'C', 2),
        ('B', 'C', 1), ('B', 'D', 5),
        ('C', 'D', 8), ('D', 'E', 2)
    ])
    .shortest_path('A', 'E'))

print(f"Path: {' → '.join(result.solution['path'])}")
print(f"Distance: {result.value}")

# Visualize with highlighted path
result.visualize()
```

### 🚚 Transportation Problem

```python
from orlearn import OR

# Minimize shipping costs
result = (OR()
    .transport(supply=[300, 400], demand=[250, 350, 100])
    .costs([
        [8, 6, 10],
        [9, 4, 5]
    ])
    .solve())

print(result)
# Shows optimal shipping plan with costs

# Visualize as network flow
result.visualize()
```

### 👥 Assignment Problem

```python
from orlearn import assign

# Assign workers to tasks (minimize time)
costs = [
    [9, 2, 7, 8],
    [6, 4, 3, 7],
    [5, 8, 1, 8],
    [7, 6, 9, 4]
]

result = assign(costs, names=['Alice', 'Bob', 'Carol', 'David'])
print(result)

# Visualize as bipartite network
result.visualize()
```

---

## Interactive Learning

### 🎮 Interactive Branch and Bound

Build the search tree yourself, choosing:
1. **Which node** to explore next
2. **Which variable** to branch on
3. **Node selection strategy** (Best-First, Depth-First, Breadth-First)

```python
from orlearn.integer_programming import InteractiveKnapsack

# Create interactive explorer
explorer = InteractiveKnapsack(
    items=[("A", 40, 4), ("B", 50, 5), ("C", 100, 10), ("D", 95, 10)],
    capacity=16,
    strategy='best_first'  # or 'depth_first', 'breadth_first'
)

# See the priority queue
print(explorer.get_status())

# Get suggestion for next step
print(explorer.suggest_next())

# Choose which variable to branch on
print(explorer.get_fractional_variables(0))  # See options
print(explorer.branch_on(0, variable='C'))   # Branch on specific variable

# Or let it auto-select
print(explorer.step())

# Visualize the tree (#1 = next in queue)
explorer.show()
```

#### Node Selection Strategies

| Strategy | Rule | Best For |
|----------|------|----------|
| `best_first` | Highest upper bound first | Finding optimal quickly |
| `depth_first` | Deepest node first (LIFO) | Finding feasible solutions fast |
| `breadth_first` | Shallowest first (FIFO) | Systematic exploration |

---

## API Reference

### Main Interface: `OR()`

```python
from orlearn import OR

# Linear Programming
OR().maximize(coefficients, names=None)
OR().minimize(coefficients, names=None)
OR().subject_to(coefficients, sense, rhs, name=None)
OR().solve()
OR().visualize()

# Integer constraints
OR().as_binary()      # 0-1 variables
OR().as_integer()     # Integer variables

# Network problems
OR().network(edges)   # List of (from, to, weight)
OR().shortest_path(source, target)
OR().max_flow(source, sink)
OR().mst()

# Transportation
OR().transport(supply, demand)
OR().costs(matrix)
```

### Convenience Functions

```python
from orlearn import assign, lp, ip, network, transport

# Quick assignment
result = assign(cost_matrix, names=None)

# Direct LP
result = lp(c, A, b, sense='max')

# Direct IP
result = ip(c, A, b, sense='max', binary=True)
```

### Specialized Classes

```python
from orlearn import GraphicalLP
from orlearn.integer_programming import Knapsack, InteractiveKnapsack
from orlearn.network import ShortestPath, MaxFlow, MST
from orlearn.transportation import TransportationProblem, AssignmentProblem
```

---

## Jupyter Notebooks

Educational notebooks with detailed explanations:

```bash
cd notebooks/
jupyter lab
```

| Notebook | Topic |
|----------|-------|
| `01_linear_programming.ipynb` | LP fundamentals, graphical method |
| `02_integer_programming.ipynb` | Integer constraints, 0-1 variables |
| `03_network_optimization.ipynb` | Shortest path, max flow, MST |
| `04_transportation_assignment.ipynb` | Transportation & assignment |
| `05_branch_and_bound.ipynb` | Interactive B&B tree building |

---

## Requirements

**Core dependencies** (automatically installed):
- `numpy` >= 1.21.0
- `scipy` >= 1.7.0
- `pulp` >= 2.7.0
- `plotly` >= 5.0.0
- `pandas` >= 1.3.0
- `networkx` >= 2.6.0

**Python version**: 3.9+

---

## Running Tests

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run tests
pytest

# With coverage
pytest --cov=orlearn --cov-report=html
```

---

## Project Structure

```
orlearn/
├── orlearn/                    # Main package
│   ├── __init__.py            # Package exports
│   ├── api.py                 # Fluent OR() interface
│   ├── core/                  # Base classes
│   ├── linear_programming/    # LP module
│   ├── integer_programming/   # IP module (includes B&B)
│   ├── network/               # Network algorithms
│   ├── transportation/        # Transportation & assignment
│   └── visualization/         # Plotly utilities
├── notebooks/                 # Jupyter tutorials
├── examples/                  # Standalone scripts
├── tests/                     # Unit tests
├── requirements.txt           # Dependencies
└── pyproject.toml            # Package config
```

---

## Contributing

Contributions welcome! See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## License

MIT License - see [LICENSE](LICENSE) for details.

---

## Acknowledgments

- Built for educational purposes in Operations Research courses
- Inspired by the clean grammar of [tidymodels/infer](https://infer.tidymodels.org/)
- Visualizations powered by [Plotly](https://plotly.com/python/)

---

<p align="center">
  <strong>Happy Learning! 📚</strong>
</p>
