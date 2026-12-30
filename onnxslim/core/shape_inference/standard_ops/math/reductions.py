"""Symbolic shapes for ONNX reductions with optional axes from opset 18."""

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
)


class ReductionHandler(ShapeHandler):
    """Infer reduction geometry without evaluating the reduction itself."""

    def __init__(self, name):
        super().__init__()
        self._name = name

    @property
    def op_type(self):
        return self._name

    def infer_shape(self, node, ctx):
        shape = ctx.get_shape(node, 0)
        if shape is None:
            return

        keep = get_attribute(node, "keepdims", 1)
        if get_opset(ctx.out_mp_) < 18:
            axes = get_attribute(node, "axes", [])
        elif len(node.input) < 2 or not node.input[1]:
            axes = []
        elif ctx.try_get_shape(node, 1) == [0]:
            # Even an unbound runtime input of length zero has a known value.
            axes = []
        elif node.input[1] in ctx.graph_inputs_:
            # An initializer exposed as an input is an overridable default.
            axes = None
        else:
            axes = as_list(ctx.try_get_value(node, 1), keep_none=True)

        if axes is None or not all(is_literal(a) for a in axes):
            output = self._runtime_shape(node, ctx, shape, keep)
            if output is None:
                return
        else:
            reduced = {handle_negative_axis(int(a), len(shape)) for a in axes}
            if not reduced and not get_attribute(node, "noop_with_empty_axes", 0):
                reduced = set(range(len(shape)))
            output = [
                1 if i in reduced else dim
                for i, dim in enumerate(shape)
                if keep or i not in reduced
            ]

        ctx.known_vi_[node.output[0]].CopyFrom(
            helper.make_tensor_value_info(
                node.output[0],
                ctx.known_vi_[node.input[0]].type.tensor_type.elem_type,
                output,
            )
        )

    @staticmethod
    def _runtime_shape(node, ctx, shape, keep):
        if keep:
            # Each dimension is either its original size or 1. Preserve singleton
            # dimensions, but do not alias the others to their input symbols.
            dims = ctx.new_symbolic_shape(len(shape), node)
            return get_shape_from_sympy_shape(
                [1 if dim == 1 else symbol for dim, symbol in zip(shape, dims)]
            )
        if ctx.try_get_shape(node, 1) == [1] and shape:
            return get_shape_from_sympy_shape(ctx.new_symbolic_shape(len(shape) - 1, node))

        # Unknown length, repeated axes and negative aliases can all make rank
        # ambiguous. Retain a declared graph output rather than guessing its rank.
        tensor = ctx.known_vi_[node.output[0]].type.tensor_type
        if not tensor.HasField("shape"):
            for output in ctx.out_mp_.graph.output:
                if output.name == node.output[0] and output.type.tensor_type.HasField("shape"):
                    tensor.shape.CopyFrom(output.type.tensor_type.shape)
                    break
        return None


# ReduceSum switches to input axes earlier. ReduceProd also propagates shape values.
for op_type in (
    "ReduceMean",
    "ReduceMin",
    "ReduceMax",
    "ReduceL1",
    "ReduceL2",
    "ReduceLogSum",
    "ReduceLogSumExp",
    "ReduceSumSquare",
):
    register_shape_handler(ReductionHandler(op_type))
