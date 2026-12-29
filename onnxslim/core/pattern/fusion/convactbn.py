import numpy as np

import onnxslim.third_party.onnx_graphsurgeon as gs
from onnxslim.core.pattern import Pattern, PatternMatcher
from onnxslim.core.pattern.registry import register_fusion_pattern


@register_fusion_pattern(priority=1)
class ConvReluBatchNormMatcher(PatternMatcher):
    # The generated Add relies on the multidirectional broadcasting introduced in opset 7.
    min_opset = 7

    def __init__(self, priority):
        """Initializes the ConvReluBatchNormMatcher for partially fusing Conv, Relu and BatchNormalization layers."""
        pattern = Pattern(
            """
            input              input  0  1 conv_0
            Conv               conv_0 1+ 1 input act_0
            Relu               act_0  1  1 conv_0 bn_0
            BatchNormalization bn_0   5  1 act_0 ? ? ? ? output
            output             output 1  0 bn_0
            """
        )
        super().__init__(pattern, priority)

    @property
    def name(self):
        """Returns the name of the FusionConvReluBN pattern."""
        return "FusionConvReluBN"

    def _reserve_name(self, base):
        """Returns a tensor name derived from base that is unused in the model, and reserves it."""
        name, index = base, 0
        while name in self.used_names:
            index += 1
            name = f"{base}_{index}"
        self.used_names.add(name)
        return name

    def rewrite(self, opset=11):
        """Moves the BatchNormalization scale into the Conv weights, leaving only an Add after the activation."""
        match_case = {}
        conv_node = self.conv_0
        act_node = self.act_0
        bn_node = self.bn_0
        if not (
            len(conv_node.users) == 1
            and len(act_node.users) == 1
            and all(isinstance(value, gs.Constant) for value in conv_node.inputs[1:])
            and all(isinstance(value, gs.Constant) for value in bn_node.inputs[1:])
            # A shared weight would have to be duplicated, which would grow the model.
            and len(conv_node.inputs[1].outputs) == 1
            and bn_node.attrs.get("training_mode", 0) == 0
            and len(bn_node.outputs) == 1
        ):
            return match_case

        # Folding into FP16/BF16 weights can overflow the Conv output before the activation, and mixed
        # precision would give the new Add mismatched input types, so require a single FP32/FP64 type.
        dtype = conv_node.inputs[0].dtype
        if dtype not in (np.float32, np.float64):
            return match_case
        if any(value.dtype != dtype for value in [*conv_node.inputs[1:], *bn_node.inputs[1:]]):
            return match_case
        intermediates = [conv_node.outputs[0], act_node.outputs[0], bn_node.outputs[0]]
        if any(value.dtype is not None and value.dtype != dtype for value in intermediates):
            return match_case

        weight = conv_node.inputs[1].values
        bn_scale, bn_bias, bn_mean, bn_var = (value.values for value in bn_node.inputs[1:5])
        channels = weight.shape[0]
        if any(value.shape != (channels,) for value in (bn_scale, bn_bias, bn_mean, bn_var)):
            return match_case

        scale = bn_scale / np.sqrt(bn_var + bn_node.attrs.get("epsilon", 1.0e-5))
        # Relu and LeakyRelu only commute with a multiplication by a non-negative factor.
        if not np.all(np.isfinite(scale) & (scale >= 0)):
            return match_case

        # Compute every folded constant before touching the graph, so that fusion can still be skipped.
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            new_weight = (weight * scale.reshape([-1] + [1] * (weight.ndim - 1))).astype(dtype)
            add_bias = (bn_bias - bn_mean * scale).reshape([channels] + [1] * (weight.ndim - 2)).astype(dtype)
            folded = [(weight, new_weight)]
            if len(conv_node.inputs) == 3:
                conv_bias = conv_node.inputs[2].values
                folded.append((conv_bias, (conv_bias * scale).astype(dtype)))
        if not all(np.all(np.isfinite(value)) for value in [add_bias, *(new for _, new in folded)]):
            return match_case
        # A positive BatchNormalization scale must not underflow a nonzero value to zero.
        for old, new in folded:
            positive = (bn_scale > 0).reshape([-1] + [1] * (old.ndim - 1))
            if np.any(positive & (old != 0) & (new == 0)):
                return match_case

        output_name = bn_node.outputs[0].name
        inputs = [conv_node.inputs[0]]
        for suffix, (_, new) in zip(("_weight", "_conv_bias"), folded):
            inputs.append(gs.Constant(self._reserve_name(output_name + suffix), values=new))
        add_constant = gs.Constant(self._reserve_name(output_name + "_bias"), values=add_bias)

        conv_outputs = list(conv_node.outputs)
        act_outputs = list(act_node.outputs)
        bn_outputs = list(bn_node.outputs)
        # ONNX node names are optional; output tensor names identify graph edges.
        conv_name = conv_outputs[0].name
        act_name = act_outputs[0].name

        for node in (conv_node, act_node, bn_node):
            node.outputs.clear()
        bn_node.inputs.clear()

        match_case[conv_name] = {
            "op": "Conv",
            "inputs": inputs,
            "outputs": conv_outputs,
            "name": conv_node.name or conv_name,
            "attrs": conv_node.attrs,
            "domain": None,
        }
        match_case[act_name] = {
            "op": act_node.op,
            "inputs": list(act_node.inputs),
            "outputs": act_outputs,
            "name": act_node.name or act_name,
            "attrs": act_node.attrs,
            "domain": None,
        }
        match_case[output_name] = {
            "op": "Add",
            "inputs": [act_outputs[0], add_constant],
            "outputs": bn_outputs,
            "name": bn_node.name or output_name,
            "attrs": {},
            "domain": None,
        }
        act_node.inputs.clear()

        return match_case


@register_fusion_pattern(priority=1)
class ConvLeakyReluBatchNormMatcher(ConvReluBatchNormMatcher):
    def __init__(self, priority):
        """Initializes the ConvLeakyReluBatchNormMatcher for partially fusing Conv, LeakyRelu and BatchNormalization."""
        pattern = Pattern(
            """
            input              input  0  1 conv_0
            Conv               conv_0 1+ 1 input act_0
            LeakyRelu          act_0  1  1 conv_0 bn_0
            BatchNormalization bn_0   5  1 act_0 ? ? ? ? output
            output             output 1  0 bn_0
            """
        )
        super(ConvReluBatchNormMatcher, self).__init__(pattern, priority)

    @property
    def name(self):
        """Returns the name of the FusionConvLeakyReluBN pattern."""
        return "FusionConvLeakyReluBN"
