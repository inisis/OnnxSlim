import numpy as np

import onnxslim.third_party.onnx_graphsurgeon as gs
from onnxslim.core.pattern import Pattern, PatternMatcher
from onnxslim.core.pattern.registry import register_fusion_pattern


@register_fusion_pattern(priority=1)
class ConvReluBatchNormMatcher(PatternMatcher):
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

        weight = conv_node.inputs[1].values
        bn_scale, bn_bias, bn_mean, bn_var = (value.values for value in bn_node.inputs[1:5])
        channels = weight.shape[0]
        if any(value.shape != (channels,) for value in (bn_scale, bn_bias, bn_mean, bn_var)):
            return match_case

        scale = bn_scale / np.sqrt(bn_var + bn_node.attrs.get("epsilon", 1.0e-5))
        # Relu and LeakyRelu only commute with a multiplication by a non-negative factor.
        if not np.all(np.isfinite(scale) & (scale >= 0)):
            return match_case

        output_name = bn_node.outputs[0].name
        new_weight = weight * scale.reshape([-1] + [1] * (weight.ndim - 1))
        inputs = [conv_node.inputs[0], gs.Constant(output_name + "_weight", values=new_weight.astype(weight.dtype))]
        if len(conv_node.inputs) == 3:
            conv_bias = conv_node.inputs[2].values
            inputs.append(
                gs.Constant(output_name + "_conv_bias", values=(conv_bias * scale).astype(conv_bias.dtype))
            )
        add_bias = (bn_bias - bn_mean * scale).reshape([channels] + [1] * (weight.ndim - 2))
        add_constant = gs.Constant(output_name + "_bias", values=add_bias.astype(bn_bias.dtype))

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
