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
    is_literal,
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

        if axes is None or not all(is_literal(axis) for axis in axes):
            self._infer_shape_with_runtime_axes(node, ctx, rank, keep_dims)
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

    def _infer_shape_with_runtime_axes(self, node, ctx, rank, keep_dims):
        """Infer the output rank when the reduced axes themselves are unknown."""
        output_rank = rank if keep_dims else None
        if not keep_dims:
            axes_shape = ctx.try_get_shape(node, 1)
            if axes_shape and len(axes_shape) == 1 and type(axes_shape[0]) is int and 0 < axes_shape[0] <= rank:
                output_rank = rank - axes_shape[0]

        if output_rank is not None:
            output_shape = get_shape_from_sympy_shape(ctx.new_symbolic_shape(output_rank, node))
            self._set_output_shape(node, ctx, output_shape)
            return

        # Native inference may return a type without shape, replacing the declared
        # graph output in known_vi_. Preserve its shape instead of losing it.
        tensor_type = ctx.known_vi_[node.output[0]].type.tensor_type
        if not tensor_type.HasField("shape"):
            for output in ctx.out_mp_.graph.output:
                if output.name == node.output[0]:
                    if output.type.tensor_type.HasField("shape"):
                        tensor_type.shape.CopyFrom(output.type.tensor_type.shape)
                    break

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
