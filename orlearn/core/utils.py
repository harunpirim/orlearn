"""
Utility functions for ORLearn package.

This module provides helper functions used across different modules
for formatting, validation, and common operations.
"""

from typing import Union, Optional
import numpy as np


def format_number(
    value: float, 
    decimals: int = 4, 
    show_sign: bool = False
) -> str:
    """
    Format a number for display.
    
    Parameters
    ----------
    value : float
        The number to format
    decimals : int
        Number of decimal places (default: 4)
    show_sign : bool
        If True, always show + or - sign
    
    Returns
    -------
    str
        Formatted number string
    
    Example
    -------
    >>> format_number(3.14159, decimals=2)
    '3.14'
    >>> format_number(5.0, decimals=2, show_sign=True)
    '+5.00'
    """
    if abs(value) < 1e-10:
        value = 0.0
    
    if show_sign:
        return f"{value:+.{decimals}f}"
    return f"{value:.{decimals}f}"


def print_table(
    data: list[list],
    headers: Optional[list[str]] = None,
    row_labels: Optional[list[str]] = None,
    title: Optional[str] = None,
    col_width: int = 12
) -> str:
    """
    Create a formatted ASCII table.
    
    Parameters
    ----------
    data : list of lists
        2D data to display
    headers : list of str, optional
        Column headers
    row_labels : list of str, optional
        Row labels
    title : str, optional
        Table title
    col_width : int
        Width of each column
    
    Returns
    -------
    str
        Formatted table string
    
    Example
    -------
    >>> data = [[1, 2, 3], [4, 5, 6]]
    >>> print(print_table(data, headers=['A', 'B', 'C']))
    """
    lines = []
    
    # Add title
    if title:
        lines.append(title)
        lines.append("=" * len(title))
    
    # Calculate column widths
    n_cols = len(data[0]) if data else 0
    widths = [col_width] * n_cols
    
    if row_labels:
        label_width = max(len(str(label)) for label in row_labels) + 2
    else:
        label_width = 0
    
    # Build header row
    if headers:
        header_row = " " * label_width
        header_row += "|".join(str(h).center(widths[i]) for i, h in enumerate(headers))
        lines.append(header_row)
        lines.append("-" * len(header_row))
    
    # Build data rows
    for i, row in enumerate(data):
        row_str = ""
        if row_labels:
            row_str = str(row_labels[i]).ljust(label_width)
        
        formatted_values = []
        for j, val in enumerate(row):
            if isinstance(val, float):
                formatted_values.append(format_number(val, decimals=2).center(widths[j]))
            else:
                formatted_values.append(str(val).center(widths[j]))
        
        row_str += "|".join(formatted_values)
        lines.append(row_str)
    
    return "\n".join(lines)


def validate_constraints(
    A: np.ndarray,
    b: np.ndarray,
    x: np.ndarray,
    constraint_types: list[str],
    tolerance: float = 1e-6
) -> tuple[bool, list[str]]:
    """
    Validate if a solution satisfies all constraints.
    
    Parameters
    ----------
    A : np.ndarray
        Constraint coefficient matrix (m x n)
    b : np.ndarray
        Right-hand side values (m,)
    x : np.ndarray
        Solution vector (n,)
    constraint_types : list of str
        List of constraint types: '<=', '>=', or '='
    tolerance : float
        Numerical tolerance for comparisons
    
    Returns
    -------
    tuple
        (is_valid, list of violation messages)
    
    Example
    -------
    >>> A = np.array([[1, 1], [2, 1]])
    >>> b = np.array([4, 5])
    >>> x = np.array([1, 2])
    >>> valid, msgs = validate_constraints(A, b, x, ['<=', '<='])
    """
    violations = []
    Ax = A @ x
    
    for i, (ax_i, b_i, ctype) in enumerate(zip(Ax, b, constraint_types)):
        if ctype == '<=' and ax_i > b_i + tolerance:
            violations.append(f"Constraint {i+1}: {ax_i:.4f} > {b_i:.4f} (should be <=)")
        elif ctype == '>=' and ax_i < b_i - tolerance:
            violations.append(f"Constraint {i+1}: {ax_i:.4f} < {b_i:.4f} (should be >=)")
        elif ctype == '=' and abs(ax_i - b_i) > tolerance:
            violations.append(f"Constraint {i+1}: {ax_i:.4f} != {b_i:.4f} (should be =)")
    
    return len(violations) == 0, violations


def check_balanced(
    supply: Union[list, np.ndarray],
    demand: Union[list, np.ndarray],
    tolerance: float = 1e-6
) -> tuple[bool, float]:
    """
    Check if supply and demand are balanced for transportation problems.
    
    Parameters
    ----------
    supply : array-like
        Supply values
    demand : array-like
        Demand values
    tolerance : float
        Numerical tolerance
    
    Returns
    -------
    tuple
        (is_balanced, difference)
    
    Example
    -------
    >>> supply = [100, 200, 300]
    >>> demand = [150, 250, 200]
    >>> balanced, diff = check_balanced(supply, demand)
    >>> print(f"Balanced: {balanced}, Difference: {diff}")
    """
    total_supply = sum(supply)
    total_demand = sum(demand)
    difference = total_supply - total_demand
    
    return abs(difference) < tolerance, difference


def create_decision_variable_names(
    n_vars: int,
    prefix: str = "x",
    start_index: int = 1
) -> list[str]:
    """
    Create a list of decision variable names.
    
    Parameters
    ----------
    n_vars : int
        Number of variables
    prefix : str
        Variable name prefix
    start_index : int
        Starting index for variable numbering
    
    Returns
    -------
    list of str
        List of variable names
    
    Example
    -------
    >>> create_decision_variable_names(3, prefix='x')
    ['x1', 'x2', 'x3']
    """
    return [f"{prefix}{i}" for i in range(start_index, start_index + n_vars)]


def format_constraint(
    coefficients: list[float],
    rhs: float,
    constraint_type: str = "<=",
    var_names: Optional[list[str]] = None
) -> str:
    """
    Format a constraint as a readable string.
    
    Parameters
    ----------
    coefficients : list of float
        Constraint coefficients
    rhs : float
        Right-hand side value
    constraint_type : str
        Type of constraint: '<=', '>=', or '='
    var_names : list of str, optional
        Variable names (default: x1, x2, ...)
    
    Returns
    -------
    str
        Formatted constraint string
    
    Example
    -------
    >>> format_constraint([2, 3], 6, '<=')
    '2x₁ + 3x₂ ≤ 6'
    """
    if var_names is None:
        var_names = create_decision_variable_names(len(coefficients))
    
    # Subscript numbers
    subscripts = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")
    
    terms = []
    for i, (coef, var) in enumerate(zip(coefficients, var_names)):
        if abs(coef) < 1e-10:
            continue
        
        # Format coefficient
        if abs(coef - 1.0) < 1e-10:
            coef_str = ""
        elif abs(coef + 1.0) < 1e-10:
            coef_str = "-"
        elif coef == int(coef):
            coef_str = str(int(coef))
        else:
            coef_str = f"{coef:.2f}"
        
        # Format variable with subscript
        var_formatted = var.translate(subscripts)
        
        term = f"{coef_str}{var_formatted}"
        
        if terms and coef > 0:
            term = "+ " + term
        elif coef < 0 and coef_str != "-":
            pass  # Negative sign is already included
        
        terms.append(term)
    
    # Constraint type symbols
    symbols = {'<=': '≤', '>=': '≥', '=': '='}
    symbol = symbols.get(constraint_type, constraint_type)
    
    # Format RHS
    if rhs == int(rhs):
        rhs_str = str(int(rhs))
    else:
        rhs_str = f"{rhs:.2f}"
    
    return f"{' '.join(terms)} {symbol} {rhs_str}"


def format_objective(
    coefficients: list[float],
    sense: str = "maximize",
    var_names: Optional[list[str]] = None
) -> str:
    """
    Format an objective function as a readable string.
    
    Parameters
    ----------
    coefficients : list of float
        Objective function coefficients
    sense : str
        'maximize' or 'minimize'
    var_names : list of str, optional
        Variable names
    
    Returns
    -------
    str
        Formatted objective function string
    
    Example
    -------
    >>> format_objective([3, 2], 'maximize')
    'Maximize: 3x₁ + 2x₂'
    """
    if var_names is None:
        var_names = create_decision_variable_names(len(coefficients))
    
    subscripts = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")
    
    terms = []
    for coef, var in zip(coefficients, var_names):
        if abs(coef) < 1e-10:
            continue
        
        if abs(coef - 1.0) < 1e-10:
            coef_str = ""
        elif abs(coef + 1.0) < 1e-10:
            coef_str = "-"
        elif coef == int(coef):
            coef_str = str(int(coef))
        else:
            coef_str = f"{coef:.2f}"
        
        var_formatted = var.translate(subscripts)
        term = f"{coef_str}{var_formatted}"
        
        if terms and coef > 0:
            term = "+ " + term
        
        terms.append(term)
    
    sense_str = sense.capitalize()
    return f"{sense_str}: Z = {' '.join(terms)}"



