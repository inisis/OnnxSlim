# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Shape handler for Split operator."""

import numpy as np
import sympy
from onnx import helper

from ...base import ShapeHandler
from ...registry import register_shape_handler
from ...utils import get_attribute, get_opset, get_shape_from_sympy_shape, handle_negative_axis, is_literal


class SplitHandler(ShapeHandler):
    """Handler for Split operator."""

    @property
    def op_type(self) -> str:
        return "Split"

    def infer_shape(self, node, ctx) -> None:
        infer_split_common(node, ctx, helper.make_tensor_value_info)


def infer_split_common(node, ctx, make_value_info_func):
    """Infers the output shape for the Split operator."""
    input_sympy_shape = ctx.get_sympy_shape(node, 0)
    axis = handle_negative_axis(get_attribute(node, "axis", 0), len(input_sympy_shape))
    op_set = get_opset(ctx.out_mp_)

    if op_set < 13:
        split = get_attribute(node, "split")
        assert ctx.try_get_value(node, 1) is None
    else:
        split = ctx.try_get_value(node, 1)
        assert get_attribute(node, "split") is None

    if split is None:
        num_outputs = len(node.output)
        axis_size = input_sympy_shape[axis]
        if node.op_type == "Split" and op_set >= 13 and len(node.input) > 1 and node.input[1]:
            # Runtime split sizes can differ even when the axis length is known.
            split = [ctx.new_symbolic_dim_from_output(node, i, axis) for i in range(num_outputs)]
        elif op_set >= 18 and get_attribute(node, "num_outputs") is not None:
            # Split-18 permits a smaller final chunk when num_outputs is explicit.
            chunk_size = sympy.ceiling(axis_size / sympy.Integer(num_outputs))
            last_chunk_size = axis_size - chunk_size * (num_outputs - 1)
            if last_chunk_size.is_negative:
                split = [ctx.new_symbolic_dim_from_output(node, i, axis) for i in range(num_outputs)]
            else:
                split = [chunk_size] * (num_outputs - 1) + [last_chunk_size]
        else:
            split = [axis_size / sympy.Integer(num_outputs)] * num_outputs
        ctx.update_computed_dims(split)
    else:
        split = [sympy.Integer(s) for s in split]

    for i_o in range(len(split)):
        vi = ctx.known_vi_[node.output[i_o]]
        vi.CopyFrom(
            make_value_info_func(
                node.output[i_o],
                ctx.known_vi_[node.input[0]].type.tensor_type.elem_type,
                get_shape_from_sympy_shape([*input_sympy_shape[:axis], split[i_o], *input_sympy_shape[axis + 1 :]]),
            )
        )
        ctx.known_vi_[vi.name] = vi

    # Propagate sympy_data through Split for value tracking
    if node.input[0] in ctx.sympy_data_ and all(is_literal(s) for s in split):
        input_data = ctx.sympy_data_[node.input[0]]
        if isinstance(input_data, list) and axis == 0:
            offset = 0
            for i_o in range(len(split)):
                size = int(split[i_o])
                ctx.sympy_data_[node.output[i_o]] = input_data[offset : offset + size]
                offset += size
        elif isinstance(input_data, np.ndarray) and axis < input_data.ndim:
            offset = 0
            for i_o in range(len(split)):
                size = int(split[i_o])
                slices = [slice(None)] * input_data.ndim
                slices[axis] = slice(offset, offset + size)
                ctx.sympy_data_[node.output[i_o]] = input_data[tuple(slices)]
                offset += size


register_shape_handler(SplitHandler())
