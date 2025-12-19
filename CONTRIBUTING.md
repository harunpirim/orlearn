# Contributing to ORLearn

Thank you for your interest in contributing to ORLearn! This document provides guidelines and information for contributors.

## 📋 Table of Contents

- [Code of Conduct](#code-of-conduct)
- [Getting Started](#getting-started)
- [Development Setup](#development-setup)
- [Making Changes](#making-changes)
- [Pull Request Process](#pull-request-process)
- [Style Guidelines](#style-guidelines)
- [Testing](#testing)
- [Documentation](#documentation)

---

## Code of Conduct

This project follows a standard code of conduct. Please be respectful and constructive in all interactions.

---

## Getting Started

### Prerequisites

- Python 3.9 or higher
- Git
- A GitHub account

### Finding Something to Work On

- Check the [Issues](https://github.com/yourusername/orlearn/issues) for open tasks
- Look for issues labeled `good first issue` if you're new
- Feel free to open a new issue to discuss a feature before implementing it

---

## Development Setup

### 1. Fork and Clone

```bash
# Fork the repo on GitHub, then:
git clone https://github.com/YOUR_USERNAME/orlearn.git
cd orlearn
```

### 2. Create Virtual Environment

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Development Dependencies

```bash
pip install -e ".[dev,notebooks]"
```

### 4. Verify Installation

```bash
pytest
```

---

## Making Changes

### 1. Create a Branch

```bash
git checkout -b feature/your-feature-name
# or
git checkout -b fix/bug-description
```

### 2. Make Your Changes

- Write clean, readable code
- Add docstrings to all public functions and classes
- Include type hints where appropriate
- Keep commits focused and atomic

### 3. Test Your Changes

```bash
# Run all tests
pytest

# Run specific test file
pytest tests/test_linear_programming.py

# Run with coverage
pytest --cov=orlearn
```

### 4. Format Your Code

```bash
# Format with black
black orlearn/ tests/

# Check with flake8
flake8 orlearn/ tests/
```

---

## Pull Request Process

### 1. Update Documentation

- Update README.md if adding new features
- Add docstrings to new functions/classes
- Update relevant notebooks if applicable

### 2. Write Tests

- Add tests for new functionality
- Ensure existing tests still pass
- Aim for good coverage of edge cases

### 3. Submit PR

1. Push your branch to your fork
2. Open a Pull Request against the `main` branch
3. Fill out the PR template with:
   - Description of changes
   - Related issue numbers
   - Testing performed
   - Screenshots (for visualization changes)

### 4. Review Process

- Address reviewer feedback promptly
- Keep the PR focused on a single feature/fix
- Be open to suggestions and discussion

---

## Style Guidelines

### Python Code

We follow PEP 8 with some modifications:

```python
# Good: Clear, descriptive names
def solve_linear_program(coefficients: List[float], constraints: List) -> Result:
    """
    Solve a linear programming problem.
    
    Parameters
    ----------
    coefficients : List[float]
        Objective function coefficients
    constraints : List
        List of constraint tuples
        
    Returns
    -------
    Result
        Solution object with value and variables
        
    Example
    -------
    >>> result = solve_linear_program([3, 2], [([1, 1], 4, '<=')])
    >>> print(result.value)
    11.0
    """
    pass
```

### Docstrings

Use NumPy-style docstrings:

```python
def function_name(param1: type, param2: type) -> return_type:
    """
    Short description.
    
    Longer description if needed.
    
    Parameters
    ----------
    param1 : type
        Description of param1
    param2 : type
        Description of param2
        
    Returns
    -------
    return_type
        Description of return value
        
    Raises
    ------
    ValueError
        When param1 is invalid
        
    Example
    -------
    >>> result = function_name(1, 2)
    >>> print(result)
    3
    """
```

### Type Hints

Use type hints for function signatures:

```python
from typing import List, Dict, Optional, Tuple, Union

def process_data(
    items: List[Tuple[str, float, float]],
    capacity: float,
    verbose: bool = False
) -> Dict[str, Union[float, List[str]]]:
    pass
```

---

## Testing

### Test Structure

```
tests/
├── __init__.py
├── test_linear_programming.py
├── test_integer_programming.py
├── test_network.py
└── test_transportation.py
```

### Writing Tests

```python
import pytest
from orlearn import OR

class TestLinearProgramming:
    """Tests for LP functionality."""
    
    def test_simple_maximize(self):
        """Test basic maximization problem."""
        result = (OR()
            .maximize([3, 2])
            .subject_to([1, 1], "<=", 4)
            .solve())
        
        assert result.value == pytest.approx(12.0)
        assert result.solution['x1'] == pytest.approx(4.0)
    
    def test_infeasible_problem(self):
        """Test that infeasible problems are handled."""
        result = (OR()
            .maximize([1, 1])
            .subject_to([1, 0], ">=", 10)
            .subject_to([1, 0], "<=", 5)
            .solve())
        
        assert result.status == 'infeasible'
```

### Running Tests

```bash
# All tests
pytest

# Verbose output
pytest -v

# Specific file
pytest tests/test_linear_programming.py

# Specific test
pytest tests/test_linear_programming.py::TestLinearProgramming::test_simple_maximize

# With coverage
pytest --cov=orlearn --cov-report=html
open htmlcov/index.html
```

---

## Documentation

### Code Documentation

- All public functions must have docstrings
- Include examples in docstrings when helpful
- Keep docstrings up-to-date with code changes

### Notebooks

When adding/updating notebooks:

1. Clear all output before committing
2. Include markdown cells explaining concepts
3. Use meaningful variable names
4. Add section headers

### README Updates

For new features:
1. Add to the appropriate section
2. Include a code example
3. Update the API reference if applicable

---

## Adding New Features

### Checklist

- [ ] Create feature branch
- [ ] Implement feature with tests
- [ ] Add docstrings with examples
- [ ] Update README if user-facing
- [ ] Add/update notebook if educational
- [ ] Run full test suite
- [ ] Format code (black, flake8)
- [ ] Submit PR with clear description

### Example: Adding a New Algorithm

1. **Create the module** in the appropriate package:
   ```python
   # orlearn/network/new_algorithm.py
   from ..core.base import ORProblem, Solution
   
   class NewAlgorithm(ORProblem):
       """
       Implementation of New Algorithm.
       
       This algorithm solves X type of problems...
       """
       pass
   ```

2. **Export from package** `__init__.py`:
   ```python
   from .new_algorithm import NewAlgorithm
   ```

3. **Add tests**:
   ```python
   # tests/test_new_algorithm.py
   def test_new_algorithm_basic():
       pass
   ```

4. **Add to fluent API** if appropriate in `api.py`

5. **Create example notebook** if educational

---

## Questions?

Feel free to:
- Open an issue for discussion
- Ask questions in PR comments
- Reach out to maintainers

Thank you for contributing! 🎉
