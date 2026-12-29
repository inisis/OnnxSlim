# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Shape handler for ReduceSum operator."""

from onnx import helper

from ...base import ShapeHandler
from ...registry import register_shape_handler
from ...utils import get_attribute, get_opset, get_shape_from_sympy_shape, handle_negative_axis


class ReduceSumHandler(ShapeHandler):
    """Handler for ReduceSum operator."""

    @property
    def op_type(self) -> str:
        return "ReduceSum"

    def infer_shape(self, node, ctx) -> None:
        keep_dims = get_attribute(node, "keepdims", 1)
        # An empty name omits the optional axes input, just like a missing slot.
        if get_opset(ctx.out_mp_) >= 13 and len(node.input) > 1 and node.input[1]:
            axes = ctx.try_get_value(node, 1)
            vi = ctx.known_vi_[node.output[0]]
            shape = ctx.get_shape(node, 0)
            axes_shape = ctx.try_get_shape(node, 1) if axes is None else None
            # A zero-length input can only contain the empty list, even at runtime.
            if axes_shape == [0] and shape is not None:
                axes = []
            if axes is None:
                if keep_dims:
                    rank = len(shape)
                else:
                    # Multiple entries may refer to the same axis. Keep the native
                    # fallback unless exactly one dimension is removed.
                    if axes_shape != [1] or not shape:
                        raise AssertionError("Cannot determine ReduceSum output rank from runtime axes")
                    rank = len(shape) - 1
                vi.CopyFrom(
                    helper.make_tensor_value_info(
                        node.output[0],
                        ctx.known_vi_[node.input[0]].type.tensor_type.elem_type,
                        get_shape_from_sympy_shape(ctx.new_symbolic_shape(rank, node)),
                    )
                )
            else:
                output_shape = []
                axes = [handle_negative_axis(a, len(shape)) for a in axes]
                if not axes and not get_attribute(node, "noop_with_empty_axes", 0):
                    axes = list(range(len(shape)))
                for i, d in enumerate(shape):
                    if i in axes:
                        if keep_dims:
                            output_shape.append(1)
                    else:
                        output_shape.append(d)
                vi.CopyFrom(
                    helper.make_tensor_value_info(
                        node.output[0],
                        ctx.known_vi_[node.input[0]].type.tensor_type.elem_type,
                        output_shape,
                    )
                )


register_shape_handler(ReduceSumHandler())
