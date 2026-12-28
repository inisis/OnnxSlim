import numpy as np

import onnxslim.third_party.onnx_graphsurgeon as gs
from onnxslim.core.pattern import Pattern, PatternMatcher
from onnxslim.core.pattern.registry import register_fusion_pattern


def _producer(tensor, op):
    """Return the node of type `op` producing `tensor`, if `tensor` has no other consumer."""
    if not isinstance(tensor, gs.Variable) or len(tensor.inputs) != 1 or len(tensor.outputs) != 1:
        return None
    node = tensor.inputs[0]
    return node if node.op == op and len(node.outputs) == 1 else None


def _is_filled(tensor, value, max_ndim):
    """Return True if `tensor` is a single-element constant equal to `value` that cannot expand rank by broadcasting."""
    if not isinstance(tensor, gs.Constant) or tensor.values.ndim > max_ndim:
        return False
    return tensor.values.size == 1 and tensor.values.item() == value


@register_fusion_pattern(priority=1, min_opset=23)
class RMSNormPatternMatcher(PatternMatcher):
    """Fuse a decomposed RMS normalization over the last axis into RMSNormalization (opset >= 23).

    Matches `scale * (x / sqrt(mean(x * x) + eps))`, where the square may also be `Pow(x, 2)` and the division
    may also be a multiplication by `Reciprocal(sqrt)` or `Div(1, sqrt)`.
    """

    def __init__(self, priority):
        # Operand order and the spelling of square/reciprocal vary between exporters, so `match` walks the graph
        # itself instead of relying on the template below, which only describes the canonical form.
        pattern = Pattern(
            """
            input  input  0 2 mul_0 div_0
            Mul    mul_0  2 1 input input mul_1
            output output 1 0 mul_0
            """
        )
        super().__init__(pattern, priority)

    @property
    def name(self):
        return "FusionRMSNorm"

    def match(self, node):
        if node.op != "Mul" or len(node.inputs) != 2 or len(node.outputs) != 1:
            return False
        for normalized, scale in (node.inputs, node.inputs[::-1]):
            if isinstance(scale, gs.Constant) and self._match_normalized(normalized, scale):
                self.node, self.scale = node, scale
                return True
        return False

    def _match_normalized(self, normalized, scale):
        if not isinstance(normalized, gs.Variable) or len(normalized.inputs) != 1:
            return False
        if node := _producer(normalized, "Div"):
            candidates = [(node.inputs[0], _producer(node.inputs[1], "Sqrt"))]
        elif node := _producer(normalized, "Mul"):
            candidates = []
            for x, inverse in (node.inputs, node.inputs[::-1]):
                if reciprocal := _producer(inverse, "Reciprocal"):
                    candidates.append((x, _producer(reciprocal.inputs[0], "Sqrt")))
                elif x.shape and (div := _producer(inverse, "Div")) and _is_filled(div.inputs[0], 1, len(x.shape)):
                    candidates.append((x, _producer(div.inputs[1], "Sqrt")))
        else:
            return False

        for x, sqrt in candidates:
            if sqrt and self._match_rms(x, sqrt, scale):
                self.x = x
                return True
        return False

    def _match_rms(self, x, sqrt, scale):
        # The scale must be a vector spanning exactly the normalized (last) dimension.
        if not x.shape or not isinstance(x.shape[-1], int) or list(scale.shape) != [x.shape[-1]]:
            return False
        if x.dtype != scale.dtype:
            return False

        add = _producer(sqrt.inputs[0], "Add")
        if add is None:
            return False
        for mean_output, eps in (add.inputs, add.inputs[::-1]):
            mean = _producer(mean_output, "ReduceMean")
            if mean is None or not isinstance(eps, gs.Constant) or eps.values.size != 1:
                continue
            if eps.values.ndim > len(x.shape) or not self._reduces_last_axis(mean, len(x.shape)):
                continue
            square = mean.inputs[0]
            if (mul := _producer(square, "Mul")) and mul.inputs[0] is x and mul.inputs[1] is x:
                self.epsilon = float(eps.values.item())
                return True
            power = _producer(square, "Pow")
            if power and power.inputs[0] is x and _is_filled(power.inputs[1], 2, len(x.shape)):
                self.epsilon = float(eps.values.item())
                return True
        return False

    @staticmethod
    def _reduces_last_axis(mean, rank):
        if not mean.attrs.get("keepdims", 1) or len(mean.inputs) != 2:
            return False
        axes = mean.inputs[1]
        return isinstance(axes, gs.Constant) and axes.values.tolist() in ([-1], [rank - 1])

    def has_intermediate_graph_output(self, graph_output_ids=None):
        pending = [tensor for tensor in self.node.inputs if tensor is not self.scale]
        while pending:
            tensor = pending.pop()
            if tensor is self.x or not isinstance(tensor, gs.Variable):
                continue
            if tensor.is_output or (graph_output_ids is not None and id(tensor) in graph_output_ids):
                return True
            pending.extend(tensor.inputs[0].inputs)
        return False

    def rewrite(self, opset=23):
        outputs = list(self.node.outputs)
        output_name = outputs[0].name
        attrs = {"axis": -1, "epsilon": self.epsilon}
        if self.x.dtype == np.float64:
            attrs["stash_type"] = 11  # keep double precision; the default computes in float32
        self.node.inputs.clear()
        self.node.outputs.clear()
        return {
            output_name: {
                "op": "RMSNormalization",
                "inputs": [self.x, self.scale],
                "outputs": outputs,
                "name": output_name,
                "attrs": attrs,
                "domain": None,
            }
        }
