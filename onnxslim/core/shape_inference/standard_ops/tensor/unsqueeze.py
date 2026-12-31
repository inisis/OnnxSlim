# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Shape handler for Unsqueeze operator."""

from onnx import helper

from ...base import ShapeHandler
from ...registry import register_shape_handler
from ...utils import (
    as_list,
    get_attribute,
    get_opset,
    get_shape_from_sympy_shape,
    get_shape_from_value_info,
    handle_negative_axis,
    is_literal,
)


class UnsqueezeHandler(ShapeHandler):
    """Handler for Unsqueeze operator."""

    @property
    def op_type(self) -> str:
        return "Unsqueeze"

    def infer_shape(self, node, ctx) -> None:
        input_shape = ctx.get_shape(node, 0)
        op_set = get_opset(ctx.out_mp_)

        axes_input = None
        if op_set < 13:
            axes = get_attribute(node, "axes")
            assert ctx.try_get_value(node, 1) is None
        else:
            # An initializer on a graph input is an overridable default.
            axes_input = ctx.graph_inputs_.get(node.input[1])
            axes = None if axes_input is not None else ctx.try_get_value(node, 1)
            assert get_attribute(node, "axes") is None

        if axes is None or not all(is_literal(axis) for axis in axes):
            shape = (
                get_shape_from_value_info(axes_input)
                if axes_input is not None
                else ctx.try_get_shape(node, 1)
            )
            count = shape[0] if shape and len(shape) == 1 else None
            if input_shape is None or type(count) is not int or count < 0:
                # Native inference can drop a declared output when the rank is unknown.
                tensor_type = ctx.known_vi_[node.output[0]].type.tensor_type
                for output in ctx.out_mp_.graph.output:
                    if output.name == node.output[0] and output.type.tensor_type.HasField("shape"):
                        tensor_type.shape.CopyFrom(output.type.tensor_type.shape)
                        break
                return

            # Unsqueeze forbids repeated axes. Their count fixes the rank, but
            # the inserted dimensions may move between runs.
            output_rank = len(input_shape) + count
            if count == 0:
                output_shape = input_shape
            elif not input_shape:
                output_shape = [1] * count
            else:
                output_shape = get_shape_from_sympy_shape(ctx.new_symbolic_shape(output_rank, node))
        else:
            output_rank = len(input_shape) + len(axes)
            axes = [handle_negative_axis(a, output_rank) for a in axes]
            dims = iter(input_shape)
            output_shape = [1 if i in axes else next(dims) for i in range(output_rank)]

        vi = ctx.known_vi_[node.output[0]]
        vi.CopyFrom(
            helper.make_tensor_value_info(
                node.output[0],
                ctx.known_vi_[node.input[0]].type.tensor_type.elem_type,
                output_shape,
            )
        )
        ctx.pass_on_sympy_data(node)
        # A scalar becomes a 1-D tensor here, and consumers such as Reshape iterate over its value.
        name = node.output[0]
        if output_rank == 1 and name in ctx.sympy_data_:
            ctx.sympy_data_[name] = as_list(ctx.sympy_data_[name], keep_none=True)


register_shape_handler(UnsqueezeHandler())
