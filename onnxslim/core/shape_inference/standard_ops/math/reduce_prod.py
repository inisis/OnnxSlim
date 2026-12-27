# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Shape handler for ReduceProd operator."""

import numpy as np
from onnx import helper

from ...base import ShapeHandler
from ...registry import register_shape_handler
from ...utils import (
    as_list,
    get_attribute,
    get_opset,
    get_shape_from_sympy_shape,
    handle_negative_axis,
    sympy_reduce_product,
)


class ReduceProdHandler(ShapeHandler):
    """Handler for ReduceProd operator."""

    @property
    def op_type(self) -> str:
        return "ReduceProd"

    def infer_shape(self, node, ctx) -> None:
        shape = ctx.get_shape(node, 0)
        if shape is None:
            return
        rank = len(shape)
        keep_dims = get_attribute(node, "keepdims", 1)

        # Opset 18 turned the axes attribute into an optional input.
        # An empty name omits that input, just like a missing slot.
        if get_opset(ctx.out_mp_) < 18:
            axes = get_attribute(node, "axes", [])
        elif len(node.input) > 1 and node.input[1]:
            axes = as_list(ctx.try_get_value(node, 1), keep_none=True)
        else:
            axes = []

        if axes is None:
            # The axes are only known at runtime, so only the rank can be kept.
            if keep_dims:
                self._set_output_shape(node, ctx, get_shape_from_sympy_shape(ctx.new_symbolic_shape(rank, node)))
            return

        axes = {handle_negative_axis(int(axis), rank) for axis in axes}
        if not axes:
            if get_attribute(node, "noop_with_empty_axes", 0):
                self._set_output_shape(node, ctx, shape)
                return
            axes = set(range(rank))

        output_shape = [1 if i in axes else dim for i, dim in enumerate(shape) if keep_dims or i not in axes]
        self._set_output_shape(node, ctx, output_shape)

        # Values are only tracked for scalars and 1-D tensors, such as the output of Shape.
        if rank <= 1:
            data = ctx.try_get_value(node, 0)
            if isinstance(data, np.ndarray):
                data = data.tolist()
            if data is not None:
                product = sympy_reduce_product(data)
                ctx.sympy_data_[node.output[0]] = [product] if output_shape else product

    @staticmethod
    def _set_output_shape(node, ctx, output_shape):
        ctx.known_vi_[node.output[0]].CopyFrom(
            helper.make_tensor_value_info(
                node.output[0],
                ctx.known_vi_[node.input[0]].type.tensor_type.elem_type,
                output_shape,
            )
        )


register_shape_handler(ReduceProdHandler())
