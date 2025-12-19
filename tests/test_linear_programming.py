"""
Tests for Linear Programming module.
"""

import pytest
import numpy as np
from orlearn.linear_programming import GraphicalLP, SimplexSolver, LPProblem


class TestGraphicalLP:
    """Test cases for GraphicalLP class."""
    
    def test_simple_maximization(self):
        """Test a simple 2-variable maximization problem."""
        problem = GraphicalLP(
            objective=[3, 2],
            constraints=[
                ([1, 1], 4, '<='),
                ([2, 1], 5, '<='),
            ],
            sense='maximize'
        )
        solution = problem.solve()
        
        assert solution.status == 'optimal'
        assert solution.objective_value == pytest.approx(11.0, rel=1e-4)
    
    def test_simple_minimization(self):
        """Test a simple 2-variable minimization problem."""
        problem = GraphicalLP(
            objective=[2, 3],
            constraints=[
                ([1, 1], 4, '>='),
                ([2, 1], 5, '>='),
            ],
            sense='minimize'
        )
        solution = problem.solve()
        
        assert solution.status == 'optimal'
        assert solution.objective_value > 0
    
    def test_corner_points(self):
        """Test that corner points are correctly identified."""
        problem = GraphicalLP(
            objective=[1, 1],
            constraints=[
                ([1, 0], 5, '<='),
                ([0, 1], 4, '<='),
            ],
            sense='maximize'
        )
        solution = problem.solve()
        
        assert len(problem.corner_points) > 0
        # Optimal should be at (5, 4)
        assert solution.variables['x'] == pytest.approx(5.0, rel=1e-4)
        assert solution.variables['y'] == pytest.approx(4.0, rel=1e-4)
    
    def test_visualization(self):
        """Test that visualization returns a figure."""
        problem = GraphicalLP(
            objective=[3, 2],
            constraints=[([1, 1], 4, '<=')],
            sense='maximize'
        )
        problem.solve()
        fig = problem.visualize()
        
        assert fig is not None
        assert hasattr(fig, 'show')
    
    def test_custom_variable_names(self):
        """Test custom variable names."""
        problem = GraphicalLP(
            objective=[45, 80],
            constraints=[([5, 20], 400, '<=')],
            sense='maximize',
            var_names=['chairs', 'tables']
        )
        solution = problem.solve()
        
        assert 'chairs' in solution.variables
        assert 'tables' in solution.variables


class TestSimplexSolver:
    """Test cases for SimplexSolver class."""
    
    def test_simple_problem(self):
        """Test simplex on a simple problem."""
        solver = SimplexSolver(
            c=[3, 2],
            A=[[1, 1], [2, 1]],
            b=[4, 5],
            verbose=False
        )
        solution = solver.solve()
        
        assert solution.status == 'optimal'
        assert len(solver.tableaus) > 0
    
    def test_iteration_tracking(self):
        """Test that iterations are tracked."""
        solver = SimplexSolver(
            c=[3, 2],
            A=[[1, 1], [2, 1]],
            b=[4, 5]
        )
        solution = solver.solve()
        
        assert solution.iterations >= 0
        assert len(solver.tableaus) > 0


class TestLPProblem:
    """Test cases for LPProblem class."""
    
    def test_variable_addition(self):
        """Test adding variables."""
        prob = LPProblem("Test", sense="maximize")
        prob.add_variable("x1", lower_bound=0)
        prob.add_variable("x2", lower_bound=0, upper_bound=10)
        
        assert "x1" in prob._variables
        assert "x2" in prob._variables
    
    def test_constraint_addition(self):
        """Test adding constraints."""
        prob = LPProblem("Test", sense="maximize")
        prob.add_variables(["x1", "x2"])
        prob.set_objective({"x1": 1, "x2": 2})
        prob.add_constraint({"x1": 1, "x2": 1}, "<=", 10, "C1")
        
        assert len(prob._constraints) == 1
    
    def test_solve(self):
        """Test solving a complete problem."""
        prob = LPProblem("Production", sense="maximize")
        prob.add_variables(["x", "y"])
        prob.set_objective({"x": 3, "y": 2})
        prob.add_constraint({"x": 1, "y": 1}, "<=", 4, "C1")
        prob.add_constraint({"x": 2, "y": 1}, "<=", 5, "C2")
        
        solution = prob.solve()
        
        assert solution.status == 'optimal'
        assert solution.objective_value > 0



