# Installation Guide

## Requirements

- **Python**: 3.9 or higher
- **Operating System**: Windows, macOS, or Linux

## Quick Install

### From PyPI (when published)

```bash
pip install orlearn
```

### From Source (recommended for development)

```bash
# Clone the repository
git clone https://github.com/yourusername/orlearn.git
cd orlearn

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install in editable mode
pip install -e .
```

## Installation Options

### Basic Installation

```bash
pip install -e .
```

Includes core dependencies:
- numpy
- scipy
- pulp
- plotly
- pandas
- networkx

### With Development Tools

```bash
pip install -e ".[dev]"
```

Adds:
- pytest (testing)
- black (formatting)
- flake8 (linting)
- mypy (type checking)

### With Jupyter Support

```bash
pip install -e ".[notebooks]"
```

Adds:
- jupyter
- jupyterlab

### Complete Installation

```bash
pip install -e ".[all]"
```

Includes everything above.

## Verify Installation

```python
# Test import
from orlearn import OR

# Run a quick example
result = OR().maximize([3, 2]).subject_to([1, 1], "<=", 4).solve()
print(result)
# Should output: ✓ Optimal: 12.0000 ...
```

Or run the quick start script:

```bash
python examples/00_quick_start.py
```

## Jupyter Notebooks

To use the interactive notebooks:

```bash
cd orlearn
jupyter lab notebooks/
```

Open any `.ipynb` file to start learning!

## Troubleshooting

### Import Errors

If you get `ModuleNotFoundError: No module named 'orlearn'`:

1. Make sure you're in the correct virtual environment
2. Reinstall with `pip install -e .`
3. Restart your Python/Jupyter kernel

### Visualization Issues

If plots don't display in Jupyter:

```python
import plotly.io as pio
pio.renderers.default = 'notebook'
```

### Solver Issues

PuLP uses the CBC solver by default, which is included. If you encounter solver errors:

```bash
pip install --upgrade pulp
```

## Updating

To update to the latest version:

```bash
cd orlearn
git pull origin main
pip install -e .
```

