"""
Tests for Integer Programming module.
"""

import pytest
import numpy as np
from orlearn.integer_programming import IntegerProgram, BranchAndBound


class TestIntegerProgram:
    """Test cases for IntegerProgram class."""
    
    def test_binary_knapsack(self):
        """Test a binary knapsack problem."""
        prob = IntegerProgram("Knapsack", sense="maximize")
        
        # Items with values and weights
        prob.add_binary_variables(["item1", "item2", "item3"])
        prob.set_objective({"item1": 60, "item2": 100, "item3": 120})
        prob.add_constraint(
            {"item1": 10, "item2": 20, "item3": 30},
            "<=", 50, "Weight"
        )
        
        solution = prob.solve()
        
        assert solution.status == 'optimal'
        # All selected items should be 0 or 1
        for val in solution.variables.values():
            assert val in [0, 1]
    
    def test_integer_variables(self):
        """Test integer variable constraints."""
        prob = IntegerProgram("Test", sense="maximize")
        prob.add_integer_variables(["x", "y"])
        prob.set_objective({"x": 3, "y": 2})
        prob.add_constraint({"x": 1, "y": 1}, "<=", 5, "C1")
        
        solution = prob.solve()
        
        assert solution.status == 'optimal'
        # Values should be integers
        assert solution.variables['x'] == int(solution.variables['x'])
        assert solution.variables['y'] == int(solution.variables['y'])
    
    def test_mixed_integer(self):
        """Test mixed integer programming."""
        prob = IntegerProgram("MIP", sense="minimize")
        prob.add_binary_variables(["y1", "y2"])
        prob.add_continuous_variables(["x1", "x2"])
        
        prob.set_objective({"x1": 1, "x2": 1, "y1": 10, "y2": 10})
        prob.add_constraint({"x1": 1, "y1": -5}, "<=", 0, "C1")
        prob.add_constraint({"x2": 1, "y2": -5}, "<=", 0, "C2")
        prob.add_constraint({"x1": 1, "x2": 1}, ">=", 3, "C3")
        
        solution = prob.solve()
        
        assert solution.status == 'optimal'


class TestBranchAndBound:
    """Test cases for BranchAndBound class."""
    
    def test_simple_ip(self):
        """Test branch and bound on simple IP."""
        bb = BranchAndBound(
            c=[8, 5],
            A=[[1, 1], [9, 5]],
            b=[6, 45],
            sense='maximize',
            verbose=False
        )
        
        solution = bb.solve()
        
        assert solution.status == 'optimal'
        # Check integer solution
        for val in solution.variables.values():
            assert abs(val - round(val)) < 1e-6
    
    def test_tree_structure(self):
        """Test that B&B tree is built correctly."""
        bb = BranchAndBound(
            c=[3, 2],
            A=[[1, 1], [2, 1]],
            b=[4, 5],
            sense='maximize'
        )
        
        solution = bb.solve()
        
        # Should have at least root node
        assert len(bb.nodes) >= 1
        # Root node should be first
        assert bb.nodes[0].node_id == 0
        assert bb.nodes[0].parent_id == -1
    
    def test_visualization(self):
        """Test B&B tree visualization."""
        bb = BranchAndBound(
            c=[3, 2],
            A=[[1, 1]],
            b=[4],
            sense='maximize'
        )
        bb.solve()
        
        fig = bb.visualize()
        assert fig is not None



