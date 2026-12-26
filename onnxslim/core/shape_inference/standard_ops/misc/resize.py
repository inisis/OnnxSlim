# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Shape handler for Resize operator."""

import numpy as np
import sympy
from onnx import helper

from ...base import ShapeHandler
from ...registry import register_shape_handler
from ...utils import get_attribute, get_opset, get_shape_from_sympy_shape, handle_negative_axis, is_literal


class ResizeHandler(ShapeHandler):
    """Handler for Resize operator."""

    @property
    def op_type(self) -> str:
        return "Resize"

    @staticmethod
    def _scale_dimension(dimension, scale):
        if sympy.sympify(dimension).is_number and sympy.sympify(scale).is_number:
            # Resize scales are float32. Round the product at that precision
            # before flooring, as ONNX Runtime does (e.g. 27 * float32(14 / 27)).
            return sympy.Integer(int(np.floor(np.float32(dimension) * np.float32(scale))))
        return sympy.floor(dimension * scale)

    @staticmethod
    def _target_sizes(node, ctx, input_sympy_shape, axes, sizes):
        policy = get_attribute(node, "keep_aspect_ratio_policy", b"stretch")
        policy = policy.decode("utf-8") if isinstance(policy, bytes) else policy
        if policy == "stretch":
            return [sympy.simplify(round(s)) for s in sizes]

        # The other policies resize every axis by one common scale.
        dims = [input_sympy_shape[axis] for axis in axes]
        if not all(is_literal(d) for d in [*dims, *sizes]):
            new_dims = ctx.new_symbolic_shape(len(input_sympy_shape), node)
            return [new_dims[axis] for axis in axes]
        ratios = [np.float32(s) / np.float32(d) for s, d in zip(sizes, dims)]
        scale = min(ratios) if policy == "not_larger" else max(ratios)
        return [sympy.Integer(int(np.floor(scale * np.float32(d) + np.float32(0.5)))) for d in dims]

    def infer_shape(self, node, ctx) -> None:
        vi = ctx.known_vi_[node.output[0]]
        input_sympy_shape = ctx.get_sympy_shape(node, 0)
        if get_opset(ctx.out_mp_) <= 10:
            scales = ctx.try_get_value(node, 1)
            if scales is not None:
                new_sympy_shape = [self._scale_dimension(d, s) for d, s in zip(input_sympy_shape, scales)]
                ctx.update_computed_dims(new_sympy_shape)
                vi.CopyFrom(
                    helper.make_tensor_value_info(
                        node.output[0],
                        ctx.known_vi_[node.input[0]].type.tensor_type.elem_type,
                        get_shape_from_sympy_shape(new_sympy_shape),
                    )
                )
        else:
            scales = ctx.try_get_value(node, 2)
            sizes = ctx.try_get_value(node, 3)
            rank = len(input_sympy_shape)
            # Since opset 18, sizes and scales only cover the dimensions listed in axes.
            axes = get_attribute(node, "axes")
            axes = list(range(rank)) if axes is None else [handle_negative_axis(a, rank) for a in axes]
            if sizes is not None:
                new_sympy_shape = list(input_sympy_shape)
                for axis, size in zip(axes, self._target_sizes(node, ctx, input_sympy_shape, axes, sizes)):
                    new_sympy_shape[axis] = size
                ctx.update_computed_dims(new_sympy_shape)
            elif scales is not None:
                new_sympy_shape = list(input_sympy_shape)
                for axis, scale in zip(axes, scales):
                    new_sympy_shape[axis] = self._scale_dimension(input_sympy_shape[axis], scale)
                ctx.update_computed_dims(new_sympy_shape)
            else:
                new_sympy_shape = ctx.new_symbolic_shape(ctx.get_shape_rank(node, 0), node)

            vi.CopyFrom(
                helper.make_tensor_value_info(
                    node.output[0],
                    ctx.known_vi_[node.input[0]].type.tensor_type.elem_type,
                    get_shape_from_sympy_shape(new_sympy_shape),
                )
            )


register_shape_handler(ResizeHandler())
