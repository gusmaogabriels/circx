"""Exact dimensional algebra for model validation. Exponents use an ordered basis."""

import ast
from fractions import Fraction

from sympy import Matrix, Rational, zeros


class UnitMismatch(ValueError):
    """Two physical dimensions disagree."""


def _rational(value):
    if isinstance(value, bool):
        raise ValueError("a dimension exponent must be rational")
    return Rational(str(Fraction(str(value))))


def _column(values):
    entries = [_rational(value) for value in values]
    if not entries:
        raise ValueError("declare at least one base dimension")
    return Matrix(entries)


def _exponent(node):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return _rational(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_exponent(node.operand)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        denominator = _exponent(node.right)
        if denominator:
            return _exponent(node.left) / denominator
    raise ValueError("use a finite numeric exponent such as -2 or (1/3)")


def dimension(expr, dimensions):
    """Return the dimension vector. Check sums before they can simplify away."""
    units = {name: _column(value) for name, value in dimensions.items()}
    if len({unit.rows for unit in units.values()}) != 1:
        raise ValueError("provide dimension vectors of the same positive length")
    one = zeros(next(iter(units.values())).rows, 1)

    def visit(node):
        if isinstance(node, ast.Name):
            if node.id not in units:
                raise ValueError(f"undeclared quantity {node.id} in {expr}")
            return units[node.id]
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return one
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            return visit(node.operand)
        if isinstance(node, ast.BinOp):
            left = visit(node.left)
            if isinstance(node.op, ast.Pow):
                return left * _exponent(node.right)
            right = visit(node.right)
            if isinstance(node.op, (ast.Add, ast.Sub)):
                if left != right:
                    raise UnitMismatch(f"incompatible sum in {expr}: {tuple(left)} vs {tuple(right)}")
                return left
            if isinstance(node.op, ast.Mult):
                return left + right
            if isinstance(node.op, ast.Div):
                return left - right
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and len(node.args) == 1 and not node.keywords):
            arg = visit(node.args[0])
            if node.func.id == "sqrt":
                return arg / 2
            if node.func.id in {"exp", "log", "Phi", "sin", "cos"}:
                if arg != one:
                    raise UnitMismatch(f"{node.func.id} needs a dimensionless argument in {expr}")
                return one
        raise ValueError(f"unsupported expression {expr}")

    return visit(ast.parse(expr, mode="eval").body)


def _json_number(value):
    return int(value) if value.q == 1 else str(value)


def pi_basis(names, dimensions, groups=None, *, repeating=None):
    """Compute or verify dimensionless monomials using exact rational arithmetic.

    With independent repeating quantities spanning the dimension matrix,
    return each remaining quantity to power one times a product of the
    references. This fixes a convention without ranking the resulting bases.
    """
    names = list(names)
    if not names or len(names) != len(set(names)):
        raise ValueError("supply distinct quantity names")
    columns = [_column(dimensions[name]) for name in names]
    if len({col.rows for col in columns}) != 1:
        raise ValueError("inconsistent dimension vector lengths")
    matrix = Matrix.hstack(*columns)
    rank = matrix.rank()
    nullity = len(names) - rank
    if repeating is not None:
        if groups is not None:
            raise ValueError("choose repeating quantities or supply groups for verification")
        refs = list(repeating)
        if len(refs) != rank or len(set(refs)) != rank or not set(refs) <= set(names):
            raise ValueError("supply one distinct declared reference per independent dimension")
        order = [names.index(name) for name in refs]
        if matrix[:, order].rank() != rank:
            raise ValueError("repeating quantities must be dimensionally independent")
        order.extend(i for i, name in enumerate(names) if name not in refs)
        # The leading independent columns are the pivots. Undo the permutation
        # so the output matrix and monomials keep the caller's input order.
        inverse = [order.index(i) for i in range(len(names))]
        vectors = [v[inverse, :] for v in matrix[:, order].nullspace()]
    elif groups is None:
        vectors = matrix.nullspace()
    else:
        vectors = []
        for group in groups:
            if set(group).difference(names):
                raise ValueError("undeclared quantity in Π basis")
            powers = _column([group.get(name, 0) for name in names])
            if matrix * powers != zeros(matrix.rows, 1):
                raise UnitMismatch("Π group has nonzero dimension")
            vectors.append(powers)
        if vectors and Matrix.hstack(*vectors).rank() != len(vectors):
            raise ValueError("dependent Π groups")
        if len(vectors) != nullity:
            raise ValueError("incomplete Π basis")
    return {
        "columns": names,
        "dimension_matrix": [[_json_number(v) for v in row] for row in matrix.tolist()],
        "rank": rank, "nullity": nullity,
        "groups": [{name: _json_number(v) for name, v in zip(names, vector) if v}
                   for vector in vectors],
    }


def reference_scales(dimensions, references):
    """Infer positive physical scales using named, independent repeating quantities.

    All input values must use a consistent unit system. A dimensionless
    variable has unit scale. Exponents are solved exactly before evaluation.
    """
    import math

    basis = pi_basis(dimensions, dimensions, repeating=references)
    scales = {k: float(v) for k, v in references.items()}
    if any(not math.isfinite(v) or v <= 0 for v in scales.values()):
        raise ValueError("reference values must be finite and positive")
    for group in basis["groups"]:
        name, = set(group).difference(references)
        log_scale = -math.fsum(float(Fraction(str(group.get(k, 0)))) * math.log(scales[k])
                               for k in references)
        scales[name] = math.exp(log_scale)
        if not scales[name] > 0:
            raise ValueError("reference scale underflows")
    return {name: scales[name] for name in dimensions}
