import onnxslim.third_party.onnx_graphsurgeon as gs
from onnxslim.core.pattern import Pattern, PatternMatcher
from onnxslim.core.pattern.registry import register_fusion_pattern


@register_fusion_pattern(priority=1)
class ConvMulMatcher(PatternMatcher):
    def __init__(self, priority):
        """Initializes the ConvMulMatcher for fusing Conv and Mul layers in an ONNX graph."""
        pattern = Pattern(
            """
            input    input  0  1 conv_0
            Conv     conv_0 1+ 1 input mul_0
            Mul      mul_0  2  1 conv_0 ? output
            output   output 1  0 mul_0
            """
        )
        super().__init__(pattern, priority)

    @property
    def name(self):
        """Returns the name of the FusionConvMul pattern."""
        return "FusionConvMul"

    def rewrite(self, opset=11):
        match_case = {}
        conv_node = self.conv_0
        mul_node = self.mul_0
        conv_weight = list(conv_node.inputs)[1]
        if len(conv_node.users) == 1 and conv_node.users[0] == mul_node and isinstance(mul_node.inputs[1], gs.Constant):
            if not all(isinstance(value, gs.Constant) for value in conv_node.inputs[1:]):
                return match_case
            mul_constant = mul_node.inputs[1].values
            # Broadcasting aligns from the right. A [C] vector scales the
            # last spatial axis, even when its size happens to equal C.
            oc_axis = 0 if conv_node.op == "Conv" else 1
            rank = len(conv_weight.shape)
            channels = conv_weight.shape[oc_axis]
            scale_shape = (1,) * (rank - mul_constant.ndim) + mul_constant.shape
            if channels != 1 and scale_shape == (1, channels) + (1,) * (rank - 2):
                reshape_shape = [1] * len(conv_weight.values.shape)
                reshape_shape[oc_axis] = -1
                mul_scale_reshaped = mul_constant.squeeze().reshape(reshape_shape)
                new_weight = conv_weight.values * mul_scale_reshaped

                inputs = []
                inputs.append(next(iter(conv_node.inputs)))

                output_name = mul_node.outputs[0].name
                inputs.append(gs.Constant(output_name + "_weight", values=new_weight))

                if len(conv_node.inputs) == 3:
                    conv_bias = conv_node.inputs[2].values
                    new_bias = conv_bias * mul_constant.squeeze()
                    inputs.append(gs.Constant(output_name + "_bias", values=new_bias))

                outputs = list(mul_node.outputs)
                conv_name = conv_node.outputs[0].name

                conv_node.outputs.clear()
                mul_node.inputs.clear()
                mul_node.outputs.clear()

                match_case[conv_name] = {
                    "op": conv_node.op,
                    "inputs": inputs,
                    "outputs": outputs,
                    "name": conv_name,
                    "attrs": conv_node.attrs,
                    "domain": None,
                }

        return match_case

@register_fusion_pattern(priority=1)
class ConvTransposeMulMatcher(ConvMulMatcher):
    def __init__(self, priority):
        """Initializes the ConvTransposeMulMatcher for fusing ConvTranspose and Mul layers in an ONNX graph."""
        pattern = Pattern(
            """
            input            input  0  1 conv_0
            ConvTranspose    conv_0 1+ 1 input mul_0
            Mul              mul_0  2  1 conv_0 ? output
            output           output 1  0 mul_0
            """
        )
        super(ConvMulMatcher, self).__init__(pattern, priority)

    @property
    def name(self):
        """Returns the name of the FusionConvTransposeMul pattern."""
        return "FusionConvTransposeMul"
