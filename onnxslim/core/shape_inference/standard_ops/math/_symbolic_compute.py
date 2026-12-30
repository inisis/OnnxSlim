# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Shared symbolic computation helper for math operators."""

import sympy

from onnxslim.third_party._sympy.functions import FloorDiv

from ...utils import is_literal


def infer_symbolic_compute_ops(node, ctx):
    """Handles symbolic computation operations for given node based on predefined functions."""

    def extremum(values, op, is_sentinel):
        """Ignore unbounded inputs unless all inputs are unbounded."""
        operands = [v for v in values if not (is_literal(v) and is_sentinel(int(v)))] or values
        return operands[0] if len(operands) == 1 else op(*operands)

    def equal(lhs, rhs):
        """Return None when the two sizes may or may not be equal at runtime."""
        difference = sympy.sympify(lhs - rhs).replace(
            lambda e: isinstance(e, FloorDiv) and e.base.is_nonnegative and e.divisor.is_positive,
            lambda e: sympy.Dummy(integer=True, nonnegative=True),
        )
        # Input dimensions are declared positive, but ONNX allows a size of zero
        sizes = {s: sympy.Dummy(integer=True, nonnegative=True) for s in difference.free_symbols if s.is_positive}
        return difference.subs(sizes).is_zero

    funcs = {
        "Add": lambda l: l[0] + l[1],
        "Div": lambda l: (int(l[0] // l[1]) if isinstance(l[0] // l[1], float) else l[0] // l[1]),
        "Equal": lambda l: equal(l[0], l[1]),
        "Floor": lambda l: sympy.floor(l[0]),
        "Max": lambda l: extremum(l, sympy.Max, lambda v: v < -ctx.int_max_),
        "Min": lambda l: extremum(l, sympy.Min, lambda v: v > ctx.int_max_),
        "Mul": lambda l: (int(l[0] * l[1]) if isinstance(l[0] * l[1], float) else l[0] * l[1]),
        "Sub": lambda l: l[0] - l[1],
        "Where": lambda l: l[1] if l[0] else l[2],
        "Neg": lambda l: -l[0],
    }
    assert node.op_type in funcs
    ctx.compute_on_sympy_data(node, funcs[node.op_type])
