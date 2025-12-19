"""
Tests for Transportation and Assignment modules.
"""

import pytest
import numpy as np
from orlearn.transportation import TransportationProblem, AssignmentProblem


class TestTransportationProblem:
    """Test cases for TransportationProblem class."""
    
    @pytest.fixture
    def balanced_problem(self):
        """Balanced transportation problem."""
        return {
            'supply': [300, 400, 300],
            'demand': [250, 350, 400],
            'costs': [
                [3, 1, 7],
                [2, 6, 5],
                [8, 3, 3],
            ]
        }
    
    def test_balanced_detection(self, balanced_problem):
        """Test that balanced problems are detected."""
        tp = TransportationProblem(**balanced_problem)
        assert tp.is_balanced
    
    def test_unbalanced_handling(self):
        """Test handling of unbalanced problems."""
        supply = [300, 400, 500]  # 1200
        demand = [250, 350, 300]  # 900
        costs = [[3, 1, 7], [2, 6, 5], [8, 3, 3]]
        
        tp = TransportationProblem(supply, demand, costs)
        # Should add dummy column
        assert tp.n > 3  # More columns than original
    
    def test_northwest_corner(self, balanced_problem):
        """Test northwest corner method."""
        tp = TransportationProblem(**balanced_problem)
        allocation = tp.northwest_corner()
        
        # Check that supply and demand are satisfied
        assert np.allclose(allocation.sum(axis=1), tp.supply)
        assert np.allclose(allocation.sum(axis=0), tp.demand)
    
    def test_minimum_cost_method(self, balanced_problem):
        """Test minimum cost method."""
        tp = TransportationProblem(**balanced_problem)
        allocation = tp.minimum_cost()
        
        assert np.allclose(allocation.sum(axis=1), tp.supply)
        assert np.allclose(allocation.sum(axis=0), tp.demand)
    
    def test_vogel_method(self, balanced_problem):
        """Test Vogel's approximation method."""
        tp = TransportationProblem(**balanced_problem)
        allocation = tp.vogel()
        
        assert np.allclose(allocation.sum(axis=1), tp.supply)
        assert np.allclose(allocation.sum(axis=0), tp.demand)
    
    def test_optimal_solution(self, balanced_problem):
        """Test optimal solution."""
        tp = TransportationProblem(**balanced_problem)
        solution = tp.solve(method='optimal')
        
        assert solution.status == 'optimal'
        assert solution.objective_value > 0
    
    def test_visualization(self, balanced_problem):
        """Test visualization."""
        tp = TransportationProblem(**balanced_problem)
        tp.solve()
        fig = tp.visualize()
        
        assert fig is not None


class TestAssignmentProblem:
    """Test cases for AssignmentProblem class."""
    
    @pytest.fixture
    def square_problem(self):
        """Square assignment problem."""
        return {
            'costs': [
                [9, 2, 7, 8],
                [6, 4, 3, 7],
                [5, 8, 1, 8],
                [7, 6, 9, 4],
            ]
        }
    
    def test_basic_assignment(self, square_problem):
        """Test basic assignment problem."""
        ap = AssignmentProblem(**square_problem)
        solution = ap.solve()
        
        assert solution.status == 'optimal'
        assert len(ap.assignments) == 4  # 4x4 matrix, 4 assignments
        
        # Each row and column should be used once
        rows = [a[0] for a in ap.assignments]
        cols = [a[1] for a in ap.assignments]
        assert len(set(rows)) == 4
        assert len(set(cols)) == 4
    
    def test_maximization(self, square_problem):
        """Test maximization assignment."""
        ap = AssignmentProblem(maximize=True, **square_problem)
        solution = ap.solve()
        
        assert solution.status == 'optimal'
    
    def test_non_square(self):
        """Test non-square assignment problem."""
        costs = [
            [9, 2, 7, 8],
            [6, 4, 3, 7],
            [5, 8, 1, 8],
        ]
        
        ap = AssignmentProblem(costs=costs)
        solution = ap.solve()
        
        assert solution.status == 'optimal'
        # Should have 3 assignments (min of rows, cols)
        assert len(ap.assignments) >= 3
    
    def test_custom_names(self, square_problem):
        """Test custom row and column names."""
        ap = AssignmentProblem(
            row_names=['Alice', 'Bob', 'Carol', 'David'],
            col_names=['Task A', 'Task B', 'Task C', 'Task D'],
            **square_problem
        )
        solution = ap.solve()
        
        assert ap.row_names[0] == 'Alice'
        assert ap.col_names[0] == 'Task A'
    
    def test_visualization(self, square_problem):
        """Test assignment visualization."""
        ap = AssignmentProblem(**square_problem)
        ap.solve()
        fig = ap.visualize()
        
        assert fig is not None



