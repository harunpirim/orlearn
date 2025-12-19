# Changelog

All notable changes to ORLearn will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2024-12-19

### Added

#### Core API
- Fluent `OR()` interface for chainable problem definition
- `Result` class with clean `__repr__` and visualization support
- Convenience functions: `assign()`, `lp()`, `ip()`, `network()`, `transport()`

#### Linear Programming
- `GraphicalLP` class for 2-variable problems with visualization
- Feasible region plotting with constraint highlighting
- Optimal point identification and display

#### Integer Programming
- `Knapsack` class with Branch and Bound implementation
- Verbose mode with step-by-step algorithm explanation
- `visualize()` - Static tree visualization with color-coded nodes
- `visualize_animated()` - Step-by-step animation with slider
- `InteractiveKnapsack` for manual tree building:
  - Variable selection for branching
  - Three node selection strategies: best_first, depth_first, breadth_first
  - Priority queue display
  - `suggest_next()` helper method

#### Network Optimization
- `ShortestPath` - Dijkstra's algorithm with path highlighting
- `MaxFlow` - Ford-Fulkerson with flow visualization
- `MST` - Minimum Spanning Tree algorithms
- Network visualization with edge weights and highlighted solutions

#### Transportation & Assignment
- `TransportationProblem` - Northwest corner and optimization
- `AssignmentProblem` - Hungarian algorithm
- Reader-friendly output with assignment details
- Bipartite network visualization

#### Visualization
- Interactive Plotly graphs for all problem types
- Color-coded nodes (branched, pruned, integer, infeasible)
- Edge labels showing decisions (x=0 exclude, x=1 include)
- Responsive layouts for Jupyter notebooks

#### Educational Features
- Jupyter notebooks for each topic
- Verbose output explaining algorithm steps
- Interactive Branch and Bound explorer
- Step-by-step animations

### Dependencies
- numpy >= 1.21.0
- scipy >= 1.7.0  
- pulp >= 2.7.0
- plotly >= 5.0.0
- pandas >= 1.3.0
- networkx >= 2.6.0

---

## Future Plans

### [0.2.0] - Planned
- Sensitivity analysis for LP
- Cutting plane methods
- More network algorithms (min-cost flow)
- Performance improvements

### [0.3.0] - Planned  
- Stochastic programming basics
- Multi-objective optimization
- Constraint programming intro

