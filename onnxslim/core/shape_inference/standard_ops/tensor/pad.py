# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Shape handler for Pad operator."""

from onnx import helper

from ...base import ShapeHandler
from ...registry import register_shape_handler
from ...utils import get_attribute, get_opset, get_shape_from_sympy_shape, handle_negative_axis, is_literal


class PadHandler(ShapeHandler):
    """Handler for Pad operator."""

    @property
    def op_type(self) -> str:
        return "Pad"

    def infer_shape(self, node, ctx) -> None:
        opset = get_opset(ctx.out_mp_)
        if opset <= 10:
            pads = get_attribute(node, "pads")
        else:
            pads = ctx.try_get_value(node, 1)

        sympy_shape = ctx.get_sympy_shape(node, 0)
        rank = len(sympy_shape)

        axes = range(rank)
        if opset >= 18 and len(node.input) > 3 and node.input[3]:
            values = ctx.try_get_value(node, 3)
            if values is None or not all(is_literal(axis) for axis in values):
                axes = None
            else:
                axes = [handle_negative_axis(int(axis), rank) for axis in values]

        if axes is None:
            new_sympy_shape = ctx.new_symbolic_shape(rank, node)
        elif pads is None:
            new_sympy_shape = list(sympy_shape)
            for axis in axes:
                new_sympy_shape[axis] = ctx.new_symbolic_dim_from_output(node, 0, axis)
        else:
            num_axes = len(axes)
            assert len(pads) == 2 * num_axes
            new_sympy_shape = list(sympy_shape)
            for axis, pad_before, pad_after in zip(axes, pads[:num_axes], pads[num_axes:]):
                new_sympy_shape[axis] += pad_before + pad_after
            ctx.update_computed_dims(new_sympy_shape)
        output_tp = ctx.known_vi_[node.input[0]].type.tensor_type.elem_type

        vi = ctx.known_vi_[node.output[0]]
        vi.CopyFrom(helper.make_tensor_value_info(node.output[0], output_tp, get_shape_from_sympy_shape(new_sympy_shape)))


register_shape_handler(PadHandler())
