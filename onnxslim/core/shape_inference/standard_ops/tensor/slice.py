# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Shape handler for Slice operator."""

import logging
import math

import numpy as np
import sympy
from onnx import helper

from onnxslim.third_party._sympy.solve import try_solve

from ...base import ShapeHandler
from ...registry import register_shape_handler
from ...utils import (
    as_list,
    get_attribute,
    get_opset,
    get_shape_from_sympy_shape,
    is_literal,
)

logger = logging.getLogger(__name__)


def slice_size(size, start, end, step) -> int:
    """Return the number of elements of a slice when all values are known."""
    size = int(size)
    # Python drops a start before the axis when going backwards, ONNX moves it to the first element
    return len(range(*slice(max(int(start), -size), int(end), int(step)).indices(size)))


def has_size_on_short_axes(expected, dim, start, end, step) -> bool:
    """Check with small values for the symbols that a slice with computed bounds has the expected size."""
    # The larger values give short axes too, when the input was downsampled
    for value in (0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128):
        size, first, last = values = [
            expr.subs(dict.fromkeys(expr.free_symbols, value)) for expr in map(sympy.sympify, (dim, start, end))
        ]
        if not all(number.is_finite for number in values):
            return False
        if size > 0 and slice_size(size, first, last, step) != expected:
            return False
    return True


class SliceHandler(ShapeHandler):
    """Handler for Slice operator."""

    @property
    def op_type(self) -> str:
        return "Slice"

    def infer_shape(self, node, ctx) -> None:
        def flatten_min(expr):
            """Returns a list with expressions split by min() for inequality proof."""
            assert isinstance(expr, sympy.Add), f"Expected a sum of two arguments, got {expr}"
            min_positions = [idx for idx in range(len(expr.args)) if isinstance(expr.args[idx], sympy.Min)]
            if len(min_positions) == 1:
                min_pos = min_positions[0]

                def replace_min_with_arg(arg_idx):
                    replaced = list(expr.args)
                    assert isinstance(replaced[min_pos], sympy.Min)
                    assert len(replaced[min_pos].args) == 2
                    replaced[min_pos] = replaced[min_pos].args[arg_idx]
                    return sympy.Add(*replaced)

                return [replace_min_with_arg(0), replace_min_with_arg(1)]
            return [expr]

        def less_equal(x, y):
            """Returns True if x is less than or equal to y."""
            try:
                return x <= y
            except TypeError:
                pass
            try:
                return y >= x
            except TypeError:
                pass
            try:
                return -x >= -y
            except TypeError:
                pass
            try:
                return -y <= -x
            except TypeError:
                pass
            try:
                return y - x >= 0
            except TypeError:
                return all(d >= 0 for d in flatten_min(y - x))

        def handle_negative_index(index, bound):
            """Normalizes a negative index to be in [0, bound)."""
            try:
                if not less_equal(0, index):
                    if is_literal(index) and index <= -ctx.int_max_:
                        return index
                    return bound + index
            except TypeError:
                logger.warning(f"Cannot determine if {index} < 0")
            return index

        if get_opset(ctx.out_mp_) <= 9:
            axes = get_attribute(node, "axes")
            starts = get_attribute(node, "starts")
            ends = get_attribute(node, "ends")
            if not axes:
                axes = list(range(len(starts)))
            steps = [1] * len(axes)
        else:
            starts = as_list(ctx.try_get_value(node, 1), keep_none=True)
            ends = as_list(ctx.try_get_value(node, 2), keep_none=True)
            axes = ctx.try_get_value(node, 3)
            steps = ctx.try_get_value(node, 4)
            if axes is None and (starts is not None or ends is not None):
                axes = list(range(len(starts if starts is not None else ends)))
            if steps is None and (starts is not None or ends is not None):
                steps = [1] * len(starts if starts is not None else ends)
            axes = as_list(axes, keep_none=True)
            steps = as_list(steps, keep_none=True)

        if ends is not None and steps is not None:
            # Going backwards, ONNX Runtime reads the largest integer as an open end, not as the end of the axis
            ends = [
                -ctx.int_max_ if is_literal(t) and t < 0 and is_literal(e) and e in (2**31 - 1, 2**63 - 1) else e
                for e, t in zip(ends, steps)
            ]

        new_sympy_shape = ctx.get_sympy_shape(node, 0)
        if starts is None or ends is None:
            if axes is None:
                for i in range(len(new_sympy_shape)):
                    new_sympy_shape[i] = ctx.new_symbolic_dim_from_output(node, 0, i)
            else:
                new_sympy_shape = get_shape_from_sympy_shape(new_sympy_shape)
                for i in axes:
                    new_sympy_shape[i] = ctx.new_symbolic_dim_from_output(node, 0, i)
        else:
            for i, s, e, t in zip(axes, starts, ends, steps):
                if all(is_literal(value) for value in (new_sympy_shape[i], s, e, t)):
                    new_sympy_shape[i] = slice_size(new_sympy_shape[i], s, e, t)
                    continue

                # A start or end before the axis is moved to its beginning. The last element is assumed to exist,
                # so an index of -1 needs no limit.
                bounds = (s, e)
                lowest_end = 0 if t > 0 else -1
                open_start = is_literal(s) and s <= -ctx.int_max_
                limit_start, limit_end = (is_literal(index) and -ctx.int_max_ < index < -1 for index in (s, e))

                if is_literal(e):
                    e = handle_negative_index(e, new_sympy_shape[i])
                if is_literal(e):
                    if e >= ctx.int_max_:
                        e = new_sympy_shape[i]
                    elif e <= -ctx.int_max_:
                        e = lowest_end
                    elif is_literal(new_sympy_shape[i]):
                        e = max(lowest_end, min(e, new_sympy_shape[i]))
                    else:
                        if e > 0:
                            e = sympy.Min(e, new_sympy_shape[i]) if e > 1 else e
                else:
                    if is_literal(new_sympy_shape[i]):
                        if new_sympy_shape[i] < 0:
                            e = sympy.Min(e, new_sympy_shape[i])
                    else:
                        try:
                            if not less_equal(e, new_sympy_shape[i]):
                                e = new_sympy_shape[i]
                        except Exception:
                            if len(e.free_symbols) == 1:
                                if try_solve((e - new_sympy_shape[i]) >= 0, next(iter(e.free_symbols))) is None:
                                    logger.warning(
                                        f"Unable to solve if {e} <= {new_sympy_shape[i]}, treat as not equal"
                                    )
                            else:
                                logger.warning(f"Unable to determine if {e} <= {new_sympy_shape[i]}, treat as equal")
                                e = new_sympy_shape[i]

                if limit_end and t < 0 and not is_literal(e):
                    e = sympy.Max(lowest_end, e)

                s = handle_negative_index(s, new_sympy_shape[i])
                if is_literal(s):
                    last_start = new_sympy_shape[i] + lowest_end
                    if is_literal(last_start):
                        s = min(s, last_start)
                    elif t < 0 and s > 0:
                        s = last_start if s >= ctx.int_max_ else sympy.Min(s, last_start)
                    s = max(0, s) if is_literal(s) else s
                extent = e - s
                if limit_start and not is_literal(s):
                    extent = sympy.Min(extent, e)

                new_dim = sympy.simplify((extent + t + (-1 if t > 0 else 1)) // t)
                if (
                    (t < 0 or open_start)
                    and is_literal(new_dim)
                    and new_dim > 0
                    and not is_literal(new_sympy_shape[i])
                ):
                    # The axis may be empty, and then there is nothing to slice
                    new_sympy_shape[i] = ctx.new_symbolic_dim_from_output(node, 0, i)
                    continue
                new_dim = max(0, new_dim) if is_literal(new_dim) else sympy.Max(0, new_dim)
                if (
                    is_literal(new_dim)
                    and not all(is_literal(bound) for bound in bounds)
                    and not has_size_on_short_axes(new_dim, new_sympy_shape[i], *bounds, t)
                ):
                    # Computed bounds can lie outside a short axis, and then the size is not a constant
                    new_dim = ctx.new_symbolic_dim_from_output(node, 0, i)
                new_sympy_shape[i] = new_dim

            ctx.update_computed_dims(new_sympy_shape)

        vi = ctx.known_vi_[node.output[0]]
        vi.CopyFrom(
            helper.make_tensor_value_info(
                node.output[0],
                vi.type.tensor_type.elem_type,
                get_shape_from_sympy_shape(new_sympy_shape),
            )
        )

        # handle sympy_data if needed, for slice in shape computation
        if (
            node.input[0] in ctx.sympy_data_
            and [0] == axes
            and starts is not None
            and len(starts) == 1
            and ends is not None
            and len(ends) == 1
            and steps is not None
            and len(steps) == 1
        ):
            data = ctx.sympy_data_[node.input[0]]
            if not isinstance(data, (list, np.ndarray)):
                return
            shape = ctx.get_shape(node, 0)
            if not shape:
                return
            start = starts[0]
            if is_literal(start) and is_literal(shape[0]):
                # Same as above, Python drops a start before the axis when going backwards
                start = max(int(start), -int(shape[0]))
            selection = slice(start, ends[0], steps[0])
            if len(shape) == 1:
                ctx.sympy_data_[node.output[0]] = data[selection]
            elif all(is_literal(dim) for dim in shape):
                # Reshape passes symbolic values on as a flat list. Slice whole
                # rows along axis 0 before flattening for the next handler.
                values = np.asarray(data, dtype=object)
                if values.size == math.prod(shape):
                    rows = values.reshape(tuple(map(int, shape)))
                    ctx.sympy_data_[node.output[0]] = rows[selection].flatten().tolist()


register_shape_handler(SliceHandler())
