"""
ORLearn Fluent API
==================

A clean, chainable interface for Operations Research problems.

The API is centered around 4 main verbs:
- `define()` - Define the problem structure
- `constrain()` - Add constraints
- `solve()` - Find the optimal solution
- `visualize()` - Create interactive visualizations

Example
-------
>>> from orlearn import OR
>>> 
>>> # Solve in one fluent chain
>>> result = (OR()
...     .maximize([3, 2])
...     .subject_to([1, 1], "<=", 4)
...     .subject_to([2, 1], "<=", 5)
...     .solve())
>>> 
>>> result.show()
"""

from __future__ import annotations
from typing import Optional, Union, Literal
from dataclasses import dataclass, field
import numpy as np

# Lazy imports for performance
_pulp = None
_nx = None


def _get_pulp():
    global _pulp
    if _pulp is None:
        import pulp
        _pulp = pulp
    return _pulp


def _get_nx():
    global _nx
    if _nx is None:
        import networkx as nx
        _nx = nx
    return _nx


@dataclass
class Result:
    """
    Clean result container for OR solutions.
    
    Attributes
    ----------
    optimal : bool
        Whether an optimal solution was found
    value : float
        Optimal objective value
    solution : dict
        Variable values at optimum
    """
    optimal: bool
    value: Optional[float] = None
    solution: dict = field(default_factory=dict)
    _problem: Optional[object] = None
    
    def __repr__(self):
        if self.optimal:
            # Clean display of solution
            clean_sol = self._clean_solution()
            return f"✓ Optimal: {self.value:.4f}\n  {clean_sol}"
        return "✗ No optimal solution found"
    
    def _clean_solution(self) -> dict:
        """Convert numpy types to native Python for clean display."""
        def clean(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, (np.integer, np.int64, np.int32)):
                return int(obj)
            elif isinstance(obj, (np.floating, np.float64, np.float32)):
                return float(obj)
            elif isinstance(obj, np.bool_):
                return bool(obj)
            elif isinstance(obj, dict):
                return {k: clean(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [clean(x) for x in obj]
            elif isinstance(obj, tuple):
                return tuple(clean(x) for x in obj)
            return obj
        
        return {k: clean(v) for k, v in self.solution.items()}
    
    def show(self):
        """Display the result."""
        print(self)
        return self
    
    def visualize(self, **kwargs):
        """Visualize the solution."""
        if self._problem and hasattr(self._problem, 'visualize'):
            # Auto-pass highlighted path for shortest path problems
            if 'path' in self.solution and 'highlight_path' not in kwargs:
                kwargs['highlight_path'] = self.solution['path']
            return self._problem.visualize(**kwargs)
        raise ValueError("No visualization available")


@dataclass
class AssignmentResult(Result):
    """Nicely formatted result for assignment problems."""
    _cost_matrix: list = field(default_factory=list)
    
    def __repr__(self):
        if not self.optimal:
            return "✗ No optimal solution found"
        
        lines = [f"✓ Optimal Total Cost: {self.value:.0f}", ""]
        
        assignments = self.solution.get('assignments', [])
        for i, j in assignments:
            cost = self._cost_matrix[i][j] if self._cost_matrix else '?'
            lines.append(f"  Row {i} → Col {j}  (cost: {cost})")
        
        return "\n".join(lines)
    
    def visualize(self, **kwargs):
        """Visualize the assignment as a network."""
        if self._problem and hasattr(self._problem, 'visualize'):
            return self._problem.visualize(**kwargs)
        raise ValueError("No visualization available")


@dataclass  
class TransportResult(Result):
    """Nicely formatted result for transportation problems."""
    _supply: list = field(default_factory=list)
    _demand: list = field(default_factory=list)
    
    def __repr__(self):
        if not self.optimal:
            return "✗ No optimal solution found"
        
        lines = [f"✓ Minimum Cost: ${self.value:.0f}", ""]
        
        allocation = self.solution.get('allocation', [])
        if allocation:
            lines.append("  Shipments:")
            for i, row in enumerate(allocation):
                for j, qty in enumerate(row):
                    if qty > 0.01:
                        lines.append(f"    Source {i+1} → Dest {j+1}: {qty:.0f} units")
        
        return "\n".join(lines)
    
    def visualize(self, **kwargs):
        """Visualize the transportation solution as a network."""
        if self._problem and hasattr(self._problem, 'visualize'):
            return self._problem.visualize(**kwargs)
        raise ValueError("No visualization available")


class OR:
    """
    Fluent interface for Operations Research problems.
    
    Examples
    --------
    **Linear Programming:**
    
    >>> result = (OR()
    ...     .maximize([3, 2])
    ...     .subject_to([1, 1], "<=", 4)
    ...     .subject_to([2, 1], "<=", 5)
    ...     .solve())
    
    **Integer Programming:**
    
    >>> result = (OR()
    ...     .maximize([60, 100, 120])
    ...     .subject_to([10, 20, 30], "<=", 50)
    ...     .as_binary()
    ...     .solve())
    
    **Shortest Path:**
    
    >>> result = (OR()
    ...     .network([('A','B',4), ('B','C',3), ('A','C',6)])
    ...     .shortest_path('A', 'C'))
    
    **Transportation:**
    
    >>> result = (OR()
    ...     .transport(supply=[100,200], demand=[150,150])
    ...     .costs([[8,6], [10,4]])
    ...     .solve())
    """
    
    def __init__(self):
        self._objective: list = []
        self._sense: str = 'maximize'
        self._constraints: list = []
        self._var_type: str = 'continuous'
        self._var_names: list = []
        self._problem_type: str = 'lp'
        
        # Network data
        self._edges: list = []
        self._directed: bool = False
        
        # Transportation data
        self._supply: list = []
        self._demand: list = []
        self._costs: list = []
        
        # Internals
        self._solved = False
        self._result: Optional[Result] = None
    
    # =========================================================================
    # OBJECTIVE DEFINITION
    # =========================================================================
    
    def maximize(self, coefficients: list, names: Optional[list] = None) -> OR:
        """
        Set objective function to maximize.
        
        Parameters
        ----------
        coefficients : list
            Coefficients for the objective function
        names : list, optional
            Variable names
        
        Returns
        -------
        OR
            Self for chaining
        
        Example
        -------
        >>> OR().maximize([3, 2])  # Maximize 3x₁ + 2x₂
        """
        self._objective = list(coefficients)
        self._sense = 'maximize'
        self._var_names = names or [f'x{i+1}' for i in range(len(coefficients))]
        return self
    
    def minimize(self, coefficients: list, names: Optional[list] = None) -> OR:
        """
        Set objective function to minimize.
        
        Parameters
        ----------
        coefficients : list
            Coefficients for the objective function
        names : list, optional
            Variable names
        
        Returns
        -------
        OR
            Self for chaining
        
        Example
        -------
        >>> OR().minimize([2, 3])  # Minimize 2x₁ + 3x₂
        """
        self._objective = list(coefficients)
        self._sense = 'minimize'
        self._var_names = names or [f'x{i+1}' for i in range(len(coefficients))]
        return self
    
    # =========================================================================
    # CONSTRAINTS
    # =========================================================================
    
    def subject_to(
        self, 
        coefficients: list, 
        sense: Literal["<=", ">=", "="], 
        rhs: float,
        name: Optional[str] = None
    ) -> OR:
        """
        Add a constraint.
        
        Parameters
        ----------
        coefficients : list
            Left-hand side coefficients
        sense : str
            "<=", ">=", or "="
        rhs : float
            Right-hand side value
        name : str, optional
            Constraint name
        
        Returns
        -------
        OR
            Self for chaining
        
        Example
        -------
        >>> OR().maximize([3,2]).subject_to([1,1], "<=", 4)
        """
        name = name or f"C{len(self._constraints) + 1}"
        self._constraints.append((coefficients, sense, rhs, name))
        return self
    
    def st(self, coefficients: list, sense: str, rhs: float) -> OR:
        """Shorthand for subject_to."""
        return self.subject_to(coefficients, sense, rhs)
    
    # =========================================================================
    # VARIABLE TYPES
    # =========================================================================
    
    def as_binary(self) -> OR:
        """Set all variables as binary (0-1)."""
        self._var_type = 'binary'
        self._problem_type = 'ip'
        return self
    
    def as_integer(self) -> OR:
        """Set all variables as integers."""
        self._var_type = 'integer'
        self._problem_type = 'ip'
        return self
    
    def as_continuous(self) -> OR:
        """Set all variables as continuous (default)."""
        self._var_type = 'continuous'
        return self
    
    # =========================================================================
    # NETWORK PROBLEMS
    # =========================================================================
    
    def network(self, edges: list, directed: bool = False) -> OR:
        """
        Define a network from edges.
        
        Parameters
        ----------
        edges : list
            List of (source, target, weight) tuples
        directed : bool
            True for directed graph
        
        Returns
        -------
        OR
            Self for chaining
        
        Example
        -------
        >>> OR().network([('A','B',4), ('B','C',3)])
        """
        self._edges = edges
        self._directed = directed
        self._problem_type = 'network'
        return self
    
    def shortest_path(self, source: str, target: str) -> Result:
        """
        Find shortest path between two nodes.
        
        Parameters
        ----------
        source : str
            Starting node
        target : str
            Ending node
        
        Returns
        -------
        Result
            Solution containing path and distance
        """
        from orlearn.network import ShortestPath
        
        sp = ShortestPath(self._edges, directed=self._directed)
        result = sp.dijkstra(source, target)
        
        return Result(
            optimal=True,
            value=result.distance,
            solution={'path': result.path},
            _problem=sp
        )
    
    def max_flow(self, source: str, sink: str) -> Result:
        """Find maximum flow from source to sink."""
        from orlearn.network import MaxFlow
        
        mf = MaxFlow(self._edges, source=source, sink=sink)
        solution = mf.solve()
        
        return Result(
            optimal=solution.is_optimal(),
            value=solution.objective_value,
            solution=solution.variables,
            _problem=mf
        )
    
    def mst(self) -> Result:
        """Find minimum spanning tree."""
        from orlearn.network import MinimumSpanningTree
        
        mst = MinimumSpanningTree(self._edges)
        result = mst.prim()
        
        return Result(
            optimal=True,
            value=result.total_weight,
            solution={'edges': result.edges},
            _problem=mst
        )
    
    # =========================================================================
    # TRANSPORTATION
    # =========================================================================
    
    def transport(self, supply: list, demand: list) -> OR:
        """
        Define a transportation problem.
        
        Parameters
        ----------
        supply : list
            Supply at each source
        demand : list
            Demand at each destination
        
        Returns
        -------
        OR
            Self for chaining
        """
        self._supply = supply
        self._demand = demand
        self._problem_type = 'transport'
        return self
    
    def costs(self, cost_matrix: list) -> OR:
        """
        Set transportation costs.
        
        Parameters
        ----------
        cost_matrix : list of lists
            Cost[i][j] = cost from source i to dest j
        
        Returns
        -------
        OR
            Self for chaining
        """
        self._costs = cost_matrix
        return self
    
    def assign(self, cost_matrix: list) -> Result:
        """
        Solve an assignment problem.
        
        Parameters
        ----------
        cost_matrix : list of lists
            Cost matrix for assignment
        
        Returns
        -------
        Result
            Optimal assignment
        """
        from orlearn.transportation import AssignmentProblem
        
        ap = AssignmentProblem(cost_matrix)
        solution = ap.solve()
        
        # Format assignments nicely
        assignments = [(int(i), int(j)) for i, j in ap.assignments]
        
        return AssignmentResult(
            optimal=solution.is_optimal(),
            value=solution.objective_value,
            solution={'assignments': assignments},
            _problem=ap,
            _cost_matrix=cost_matrix
        )
    
    # =========================================================================
    # SOLVE
    # =========================================================================
    
    def solve(self, verbose: bool = False) -> Result:
        """
        Solve the defined problem.
        
        Parameters
        ----------
        verbose : bool
            Print progress
        
        Returns
        -------
        Result
            Solution object
        """
        if self._problem_type == 'transport':
            return self._solve_transport(verbose)
        elif self._problem_type == 'network':
            raise ValueError("Use shortest_path(), max_flow(), or mst() for networks")
        else:
            return self._solve_lp_ip(verbose)
    
    def _solve_lp_ip(self, verbose: bool) -> Result:
        """Solve LP or IP problem."""
        pulp = _get_pulp()
        
        # Create problem
        sense = pulp.LpMaximize if self._sense == 'maximize' else pulp.LpMinimize
        prob = pulp.LpProblem("Problem", sense)
        
        # Create variables
        cat_map = {
            'continuous': pulp.LpContinuous,
            'integer': pulp.LpInteger,
            'binary': pulp.LpBinary,
        }
        cat = cat_map[self._var_type]
        
        variables = []
        for i, name in enumerate(self._var_names):
            lb = 0 if self._var_type != 'binary' else None
            ub = 1 if self._var_type == 'binary' else None
            var = pulp.LpVariable(name, lowBound=lb, upBound=ub, cat=cat)
            variables.append(var)
        
        # Objective
        prob += pulp.lpSum(c * v for c, v in zip(self._objective, variables))
        
        # Constraints
        for coeffs, sense_str, rhs, name in self._constraints:
            expr = pulp.lpSum(c * v for c, v in zip(coeffs, variables))
            if sense_str == '<=':
                prob += expr <= rhs, name
            elif sense_str == '>=':
                prob += expr >= rhs, name
            else:
                prob += expr == rhs, name
        
        # Solve
        prob.solve(pulp.PULP_CBC_CMD(msg=0))
        
        if prob.status == pulp.LpStatusOptimal:
            solution = {var.name: var.varValue for var in variables}
            
            # Clean up binary/integer values
            if self._var_type in ['binary', 'integer']:
                solution = {k: int(round(v)) for k, v in solution.items()}
            
            self._result = Result(
                optimal=True,
                value=pulp.value(prob.objective),
                solution=solution
            )
        else:
            self._result = Result(optimal=False)
        
        self._solved = True
        return self._result
    
    def _solve_transport(self, verbose: bool) -> TransportResult:
        """Solve transportation problem."""
        from orlearn.transportation import TransportationProblem
        
        tp = TransportationProblem(
            self._supply, self._demand, self._costs,
            verbose=verbose
        )
        solution = tp.solve()
        
        return TransportResult(
            optimal=solution.is_optimal(),
            value=solution.objective_value,
            solution={'allocation': tp.allocation.tolist()},
            _problem=tp,
            _supply=self._supply,
            _demand=self._demand
        )
    
    # =========================================================================
    # VISUALIZATION
    # =========================================================================
    
    def visualize(self, **kwargs):
        """Visualize the problem (call after solve)."""
        if self._result and self._result._problem:
            return self._result._problem.visualize(**kwargs)
        
        # For LP with 2 variables, use graphical
        if len(self._objective) == 2 and self._var_type == 'continuous':
            from orlearn.linear_programming import GraphicalLP
            
            constraints = [
                (coeffs, rhs, sense)
                for coeffs, sense, rhs, _ in self._constraints
            ]
            
            gp = GraphicalLP(
                objective=self._objective,
                constraints=constraints,
                sense=self._sense,
                var_names=self._var_names
            )
            gp.solve()
            return gp.visualize(**kwargs)
        
        raise ValueError("Visualization not available for this problem type")


# =============================================================================
# MODULE-LEVEL CONVENIENCE FUNCTIONS
# =============================================================================

def lp() -> OR:
    """Create a new Linear Programming problem."""
    return OR()


def ip() -> OR:
    """Create a new Integer Programming problem."""
    return OR().as_integer()


def network(edges: list, directed: bool = False) -> OR:
    """Create a new network problem."""
    return OR().network(edges, directed)


def transport(supply: list, demand: list) -> OR:
    """Create a new transportation problem."""
    return OR().transport(supply, demand)


def assign(cost_matrix: list) -> Result:
    """Solve an assignment problem directly."""
    return OR().assign(cost_matrix)

