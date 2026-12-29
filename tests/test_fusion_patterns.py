import os
import tempfile
import unittest

import numpy as np
import onnx
import onnx.helper as helper
import onnx.numpy_helper as numpy_helper
from onnx import TensorProto
from onnx.reference import ReferenceEvaluator
from utils import run_onnx

import onnxslim
from onnxslim.core.pattern.fusion.concat_reshape import ConcatReshapeMatcher
from onnxslim.core.pattern.fusion.convadd import ConvAddMatcher, ConvTransposeAddMatcher
from onnxslim.core.pattern.fusion.convbn import ConvBatchNormMatcher, ConvTransposeBatchNormMatcher
from onnxslim.core.pattern.fusion.convmul import ConvMulMatcher, ConvTransposeMulMatcher
from onnxslim.core.pattern.fusion.gelu import GeluPatternMatcher
from onnxslim.core.pattern.fusion.gemm import (
    GemmAddPatternMatcher,
    MatMulAddPatternMatcher,
)
from onnxslim.core.pattern.fusion.padconv import PadConvMatcher
from onnxslim.core.pattern.fusion.reduce import ReducePatternMatcher


def _conv_act_bn_model(activation, values, elem_type):
    """Build a single-channel Conv -> activation -> BatchNormalization model with initializers from values."""
    conv_inputs = ["x", "w", "b"] if "b" in values else ["x", "w"]
    graph = helper.make_graph(
        [
            helper.make_node("Conv", conv_inputs, ["c"]),
            helper.make_node(activation, ["c"], ["a"]),
            helper.make_node("BatchNormalization", ["a", "scale", "bias", "mean", "var"], ["y"]),
        ],
        "conv_act_bn",
        [helper.make_tensor_value_info("x", elem_type, [1, 1, 2, 2])],
        [helper.make_tensor_value_info("y", elem_type, [1, 1, 2, 2])],
        [numpy_helper.from_array(value, name=name) for name, value in values.items()],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)


class TestFusionPatterns(unittest.TestCase):
    def test_conv_activation_bn_partial_fusion(self):
        """Conv -> [Leaky]Relu -> BN keeps only an Add when the BN scale is non-negative."""
        rng = np.random.default_rng(0)
        x = rng.standard_normal((2, 3, 8, 8)).astype(np.float32)
        cases = [
            ("Relu", {}, [0.5, 0.0, 2.0, 1.5], True, True),
            ("LeakyRelu", {"alpha": 0.2}, [0.5, 1.0, 2.0, 1.5], False, True),
            ("Relu", {}, [0.5, -1.0, 2.0, 1.5], True, False),
        ]
        for activation, attrs, scale, has_bias, fused in cases:
            with self.subTest(activation=activation, scale=scale):
                values = {"w": rng.standard_normal((4, 3, 3, 3))}
                if has_bias:
                    values["b"] = rng.standard_normal(4)
                values.update(scale=np.array(scale), bias=rng.standard_normal(4))
                values.update(mean=rng.standard_normal(4), var=rng.random(4) + 0.1)
                nodes = [
                    helper.make_node("Conv", ["x", "w", "b"] if has_bias else ["x", "w"], ["c"]),
                    helper.make_node(activation, ["c"], ["a"], **attrs),
                    helper.make_node("BatchNormalization", ["a", "scale", "bias", "mean", "var"], ["y"]),
                ]
                graph = helper.make_graph(
                    nodes,
                    "conv_act_bn",
                    [helper.make_tensor_value_info("x", TensorProto.FLOAT, list(x.shape))],
                    [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 4, 6, 6])],
                    [numpy_helper.from_array(v.astype(np.float32), name=k) for k, v in values.items()],
                )
                model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)

                slimmed = onnxslim.slim(model)

                ops = [node.op_type for node in slimmed.graph.node]
                expected_last = "Add" if fused else "BatchNormalization"
                self.assertEqual(ops, ["Conv", activation, expected_last])
                expected = ReferenceEvaluator(model).run(None, {"x": x})[0]
                actual = ReferenceEvaluator(slimmed).run(None, {"x": x})[0]
                np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)

    def test_conv_activation_bn_skips_fp16_overflow(self):
        """FP16 weights are not scaled, as the scaled Conv output could overflow before the activation."""
        x = np.full((1, 1, 2, 2), 10, dtype=np.float16)
        for activation in ("Relu", "LeakyRelu"):
            with self.subTest(activation=activation):
                values = {"w": [[[[100]]]], "scale": [100], "bias": [0], "mean": [1000], "var": [1]}
                model = _conv_act_bn_model(
                    activation,
                    {name: np.array(value, dtype=np.float16) for name, value in values.items()},
                    TensorProto.FLOAT16,
                )

                slimmed = onnxslim.slim(model)

                self.assertIn("BatchNormalization", [node.op_type for node in slimmed.graph.node])
                expected = ReferenceEvaluator(model).run(None, {"x": x})[0]
                actual = ReferenceEvaluator(slimmed).run(None, {"x": x})[0]
                self.assertTrue(np.all(np.isfinite(actual)))
                np.testing.assert_array_equal(actual, expected)

    def test_conv_activation_bn_skips_mixed_precision(self):
        """Fusion is skipped when the BatchNormalization parameters do not share the input type."""
        cases = [(TensorProto.FLOAT16, np.float16), (TensorProto.FLOAT, np.float32)]
        for activation in ("Relu", "LeakyRelu"):
            for elem_type, dtype in cases:
                with self.subTest(activation=activation, dtype=dtype):
                    values = {
                        "w": np.ones((1, 1, 1, 1), dtype=dtype),
                        "scale": np.ones(1, dtype=np.float16),
                        "bias": np.ones(1, dtype=np.float16),
                        "mean": np.zeros(1, dtype=np.float32),
                        "var": np.ones(1, dtype=np.float32),
                    }
                    model = _conv_act_bn_model(activation, values, elem_type)
                    onnx.checker.check_model(model, full_check=True)

                    slimmed = onnxslim.slim(model)

                    onnx.checker.check_model(slimmed, full_check=True)
                    self.assertIn("BatchNormalization", [node.op_type for node in slimmed.graph.node])

    def test_conv_activation_bn_avoids_name_collisions(self):
        """Generated initializer names do not overwrite existing tensors."""
        x = np.arange(4, dtype=np.float32).reshape(1, 1, 2, 2)
        taken = {"y_weight": 3.0, "y_conv_bias": 5.0, "y_bias": 7.0}
        for activation in ("Relu", "LeakyRelu"):
            with self.subTest(activation=activation):
                values = {"w": [[[[2]]]], "b": [1], "scale": [2], "bias": [1], "mean": [0.5], "var": [1]}
                values.update(taken)
                model = _conv_act_bn_model(
                    activation,
                    {name: np.array(value, dtype=np.float32) for name, value in values.items()},
                    TensorProto.FLOAT,
                )
                for name in taken:
                    model.graph.node.append(helper.make_node("Add", ["x", name], [f"{name}_out"]))
                    model.graph.output.append(
                        helper.make_tensor_value_info(f"{name}_out", TensorProto.FLOAT, list(x.shape))
                    )

                slimmed = onnxslim.slim(model)

                onnx.checker.check_model(slimmed, full_check=True)
                self.assertNotIn("BatchNormalization", [node.op_type for node in slimmed.graph.node])
                names = [value.name for value in [*slimmed.graph.input, *slimmed.graph.initializer]]
                names += [name for node in slimmed.graph.node for name in node.output]
                self.assertEqual(len(names), len(set(names)))
                expected = ReferenceEvaluator(model).run(None, {"x": x})
                actual = ReferenceEvaluator(slimmed).run(None, {"x": x})
                self.assertEqual(len(actual), len(expected))
                for result, reference in zip(actual, expected):
                    np.testing.assert_allclose(result, reference, rtol=1e-5)

    def test_conv_activation_bn_skips_opset6(self):
        """Fusion is skipped before opset 7, where the Add lacks multidirectional broadcasting."""
        for activation in ("Relu", "LeakyRelu"):
            with self.subTest(activation=activation):
                values = {"w": [[[[2]]]], "scale": [2], "bias": [1], "mean": [0.5], "var": [1]}
                model = _conv_act_bn_model(
                    activation,
                    {name: np.array(value, dtype=np.float32) for name, value in values.items()},
                    TensorProto.FLOAT,
                )
                model.opset_import[0].version = 6
                model.graph.node[-1].attribute.append(helper.make_attribute("is_test", 1))
                onnx.checker.check_model(model, full_check=True)

                slimmed = onnxslim.slim(model)

                onnx.checker.check_model(slimmed, full_check=True)
                ops = [node.op_type for node in slimmed.graph.node]
                self.assertEqual(ops, ["Conv", activation, "BatchNormalization"])

    def test_convmul_pattern(self):
        # Test the ConvMul pattern matcher
        matcher = ConvMulMatcher(1)
        self.assertTrue(hasattr(matcher, "match"))
        self.assertTrue(hasattr(matcher, "rewrite"))

        # Create a model with Conv + Mul pattern
        input_tensor = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 224, 224])
        output_tensor = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3, 112, 112])

        # Create weights for Conv and scale factors for Mul (both 4D)
        weights = numpy_helper.from_array(np.random.randn(3, 3, 3, 3).astype(np.float32), name="weights")
        bias = numpy_helper.from_array(np.random.randn(3).astype(np.float32), name="bias")
        scale_factors = numpy_helper.from_array(np.random.randn(1, 3, 1, 1).astype(np.float32), name="scale_factors")

        # Create Conv node
        conv_node = helper.make_node(
            "Conv",
            ["input", "weights", "bias"],
            ["conv_output"],
            kernel_shape=[3, 3],
            strides=[2, 2],
            pads=[1, 1, 1, 1],
            dilations=[1, 1],
        )

        # Create Mul node with 4D scale factors
        mul_node = helper.make_node(
            "Mul",
            ["conv_output", "scale_factors"],
            ["output"],
        )

        graph = helper.make_graph(
            [conv_node, mul_node],
            "convmul-test",
            [input_tensor],
            [output_tensor],
            initializer=[weights, bias, scale_factors],
        )

        model = helper.make_model(graph, producer_name="onnxslim-test")
        model.opset_import[0].version = 11

        model.ir_version = 7
        # Test with onnxslim optimization
        input_data = np.random.randn(1, 3, 224, 224).astype(np.float32)

        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
            onnx.save(model, f.name)
            original_output = run_onnx(f.name, {"input": input_data})

            # Optimize the model
            optimized_model = onnxslim.slim(model)
            onnx.save(optimized_model, f.name)
            optimized_output = run_onnx(f.name, {"input": input_data})

            # Check that the outputs are the same
            np.testing.assert_allclose(original_output["output"], optimized_output["output"], rtol=1e-5)

            # Check that the nodes were fused
            self.assertLess(len(optimized_model.graph.node), len(model.graph.node))

        os.unlink(f.name)

    def test_convadd_pattern(self):
        # Test the ConvAdd pattern matcher
        matcher = ConvAddMatcher(1)
        self.assertTrue(hasattr(matcher, "match"))
        self.assertTrue(hasattr(matcher, "rewrite"))

        # Create a model with Conv + Add pattern
        input_tensor = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 224, 224])
        output_tensor = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3, 112, 112])

        # Create weights and bias
        weights = numpy_helper.from_array(np.random.randn(3, 3, 3, 3).astype(np.float32), name="weights")
        bias = numpy_helper.from_array(np.random.randn(1, 3, 1, 1).astype(np.float32), name="bias")

        # Create Conv node
        conv_node = helper.make_node(
            "Conv",
            ["input", "weights"],
            ["conv_output"],
            kernel_shape=[3, 3],
            strides=[2, 2],
            pads=[1, 1, 1, 1],
            dilations=[1, 1],
        )

        # Create Add node
        add_node = helper.make_node(
            "Add",
            ["conv_output", "bias"],
            ["output"],
        )

        graph = helper.make_graph(
            [conv_node, add_node], "convadd-test", [input_tensor], [output_tensor], initializer=[weights, bias]
        )

        model = helper.make_model(graph, producer_name="onnxslim-test")
        model.opset_import[0].version = 11

        model.ir_version = 7
        # Test with onnxslim optimization
        input_data = np.random.randn(1, 3, 224, 224).astype(np.float32)

        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
            onnx.save(model, f.name)
            original_output = run_onnx(f.name, {"input": input_data})

            # Optimize the model
            optimized_model = onnxslim.slim(model)
            onnx.save(optimized_model, f.name)
            optimized_output = run_onnx(f.name, {"input": input_data})

            # Check that the outputs are the same
            np.testing.assert_allclose(original_output["output"], optimized_output["output"], rtol=1e-5)

            # Check that the nodes were fused
            self.assertLess(len(optimized_model.graph.node), len(model.graph.node))

        os.unlink(f.name)

    def test_convbn_pattern(self):
        # Test the ConvBN pattern matcher
        matcher = ConvBatchNormMatcher(1)
        self.assertTrue(hasattr(matcher, "match"))
        self.assertTrue(hasattr(matcher, "rewrite"))

        # Create a model with Conv + BatchNormalization pattern
        input_tensor = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 224, 224])
        output_tensor = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 16, 112, 112])

        # Create weights for Conv
        weights = numpy_helper.from_array(np.random.randn(16, 3, 3, 3).astype(np.float32), name="weights")

        # Create parameters for BatchNormalization
        scale = numpy_helper.from_array(np.random.randn(16).astype(np.float32), name="scale")
        bias = numpy_helper.from_array(np.random.randn(16).astype(np.float32), name="bias")
        mean = numpy_helper.from_array(np.random.randn(16).astype(np.float32), name="mean")
        var = numpy_helper.from_array(np.abs(np.random.randn(16)).astype(np.float32), name="var")

        # Create Conv node
        conv_node = helper.make_node(
            "Conv",
            ["input", "weights"],
            ["conv_output"],
            kernel_shape=[3, 3],
            strides=[2, 2],
            pads=[1, 1, 1, 1],
        )

        # Create BatchNormalization node
        bn_node = helper.make_node(
            "BatchNormalization",
            ["conv_output", "scale", "bias", "mean", "var"],
            ["output"],
            epsilon=1e-5,
        )

        graph = helper.make_graph(
            [conv_node, bn_node],
            "convbn-test",
            [input_tensor],
            [output_tensor],
            initializer=[weights, scale, bias, mean, var],
        )

        model = helper.make_model(graph, producer_name="onnxslim-test")
        model.opset_import[0].version = 11

        model.ir_version = 7
        # Test with onnxslim optimization
        input_data = np.random.randn(1, 3, 224, 224).astype(np.float32)

        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
            onnx.save(model, f.name)
            original_output = run_onnx(f.name, {"input": input_data})

            # Optimize the model
            optimized_model = onnxslim.slim(model)
            onnx.save(optimized_model, f.name)
            optimized_output = run_onnx(f.name, {"input": input_data})

            # Check that the outputs are the same
            np.testing.assert_allclose(original_output["output"], optimized_output["output"], atol=1e-3)

            # Check that the nodes were fused
            self.assertLess(len(optimized_model.graph.node), len(model.graph.node))

        os.unlink(f.name)

    def test_convbn_pattern_with_multiple_unnamed_convs(self):
        input_tensor = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 2, 4, 4])
        output_a = helper.make_tensor_value_info("output_a", TensorProto.FLOAT, [1, 2, 4, 4])
        output_b = helper.make_tensor_value_info("output_b", TensorProto.FLOAT, [1, 2, 4, 4])

        initializers = []
        nodes = []
        for suffix in ("a", "b"):
            initializers.extend(
                [
                    numpy_helper.from_array(np.ones((2, 2, 1, 1), dtype=np.float32), name=f"weights_{suffix}"),
                    numpy_helper.from_array(np.ones(2, dtype=np.float32), name=f"scale_{suffix}"),
                    numpy_helper.from_array(np.zeros(2, dtype=np.float32), name=f"bias_{suffix}"),
                    numpy_helper.from_array(np.zeros(2, dtype=np.float32), name=f"mean_{suffix}"),
                    numpy_helper.from_array(np.ones(2, dtype=np.float32), name=f"var_{suffix}"),
                ]
            )
            nodes.extend(
                [
                    helper.make_node("Conv", ["input", f"weights_{suffix}"], [f"conv_output_{suffix}"]),
                    helper.make_node(
                        "BatchNormalization",
                        [
                            f"conv_output_{suffix}",
                            f"scale_{suffix}",
                            f"bias_{suffix}",
                            f"mean_{suffix}",
                            f"var_{suffix}",
                        ],
                        [f"output_{suffix}"],
                    ),
                ]
            )

        graph = helper.make_graph(
            nodes,
            "unnamed-convbn-test",
            [input_tensor],
            [output_a, output_b],
            initializer=initializers,
        )
        model = helper.make_model(graph, producer_name="onnxslim-test", opset_imports=[helper.make_opsetid("", 11)])
        model.ir_version = 7

        optimized_model = onnxslim.slim(model)
        onnx.checker.check_model(optimized_model)

        conv_nodes = [node for node in optimized_model.graph.node if node.op_type == "Conv"]
        self.assertEqual(len(conv_nodes), 2)
        self.assertEqual({node.name for node in conv_nodes}, {"conv_output_a", "conv_output_b"})
        self.assertFalse(any(node.op_type == "BatchNormalization" for node in optimized_model.graph.node))

    def test_convtransposemul_pattern(self):
        # Test the ConvTransposeMul pattern matcher
        matcher = ConvTransposeMulMatcher(1)
        self.assertTrue(hasattr(matcher, "match"))
        self.assertTrue(hasattr(matcher, "rewrite"))

        # Create a model with ConvTranspose + Mul pattern
        input_tensor = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 224, 224])
        output_tensor = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3, 448, 448])

        # Create weights for ConvTranspose and scale factors for Mul (both 4D)
        weights = numpy_helper.from_array(np.random.randn(3, 3, 3, 3).astype(np.float32), name="weights")
        bias = numpy_helper.from_array(np.random.randn(3).astype(np.float32), name="bias")
        scale_factors = numpy_helper.from_array(np.random.randn(1, 3, 1, 1).astype(np.float32), name="scale_factors")

        # Create ConvTranspose node
        convt_node = helper.make_node(
            "ConvTranspose",
            ["input", "weights", "bias"],
            ["convt_output"],
            kernel_shape=[3, 3],
            strides=[2, 2],
            pads=[1, 1, 1, 1],
            output_padding=[1, 1],
            dilations=[1, 1],
        )

        # Create Mul node with 4D scale factors
        mul_node = helper.make_node(
            "Mul",
            ["convt_output", "scale_factors"],
            ["output"],
        )

        graph = helper.make_graph(
            [convt_node, mul_node],
            "convtransposemul-test",
            [input_tensor],
            [output_tensor],
            initializer=[weights, bias, scale_factors],
        )

        model = helper.make_model(graph, producer_name="onnxslim-test")
        model.opset_import[0].version = 11

        model.ir_version = 7
        # Test with onnxslim optimization
        input_data = np.random.randn(1, 3, 224, 224).astype(np.float32)

        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
            onnx.save(model, f.name)
            original_output = run_onnx(f.name, {"input": input_data})

            # Optimize the model
            optimized_model = onnxslim.slim(model)
            onnx.save(optimized_model, f.name)
            optimized_output = run_onnx(f.name, {"input": input_data})

            # Check that the outputs are the same
            np.testing.assert_allclose(original_output["output"], optimized_output["output"], rtol=1e-5, atol=1e-5)

            # Check that the nodes were fused
            self.assertLess(len(optimized_model.graph.node), len(model.graph.node))

        os.unlink(f.name)

    def test_convtransposeadd_pattern(self):
        # Test the ConvTransposeAdd pattern matcher
        matcher = ConvTransposeAddMatcher(1)
        self.assertTrue(hasattr(matcher, "match"))
        self.assertTrue(hasattr(matcher, "rewrite"))

        # Create a model with ConvTranspose + Add pattern
        input_tensor = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 224, 224])
        output_tensor = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3, 448, 448])

        # Create weights and bias
        weights = numpy_helper.from_array(np.random.randn(3, 3, 3, 3).astype(np.float32), name="weights")
        bias = numpy_helper.from_array(np.random.randn(1, 3, 1, 1).astype(np.float32), name="bias")

        # Create ConvTranspose node
        convt_node = helper.make_node(
            "ConvTranspose",
            ["input", "weights"],
            ["convt_output"],
            kernel_shape=[3, 3],
            strides=[2, 2],
            pads=[1, 1, 1, 1],
            output_padding=[1, 1],
            dilations=[1, 1],
        )

        # Create Add node
        add_node = helper.make_node(
            "Add",
            ["convt_output", "bias"],
            ["output"],
        )

        graph = helper.make_graph(
            [convt_node, add_node], "convtransposeadd-test", [input_tensor], [output_tensor], initializer=[weights, bias]
        )

        model = helper.make_model(graph, producer_name="onnxslim-test")
        model.opset_import[0].version = 11

        model.ir_version = 7
        # Test with onnxslim optimization
        input_data = np.random.randn(1, 3, 224, 224).astype(np.float32)

        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
            onnx.save(model, f.name)
            original_output = run_onnx(f.name, {"input": input_data})

            # Optimize the model
            optimized_model = onnxslim.slim(model)
            onnx.save(optimized_model, f.name)
            optimized_output = run_onnx(f.name, {"input": input_data})

            # Check that the outputs are the same
            np.testing.assert_allclose(original_output["output"], optimized_output["output"], rtol=1e-5, atol=1e-5)

            # Check that the nodes were fused
            self.assertLess(len(optimized_model.graph.node), len(model.graph.node))

        os.unlink(f.name)

    def test_convtransposebn_pattern(self):
        # Test the ConvTransposeBN pattern matcher
        matcher = ConvTransposeBatchNormMatcher(1)
        self.assertTrue(hasattr(matcher, "match"))
        self.assertTrue(hasattr(matcher, "rewrite"))

        # Create a model with ConvTranspose + BatchNormalization pattern
        input_tensor = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 224, 224])
        output_tensor = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 16, 448, 448])

        # Create weights for ConvTranspose
        weights = numpy_helper.from_array(np.random.randn(3, 16, 3, 3).astype(np.float32), name="weights")

        # Create parameters for BatchNormalization
        scale = numpy_helper.from_array(np.random.randn(16).astype(np.float32), name="scale")
        bias = numpy_helper.from_array(np.random.randn(16).astype(np.float32), name="bias")
        mean = numpy_helper.from_array(np.random.randn(16).astype(np.float32), name="mean")
        var = numpy_helper.from_array(np.abs(np.random.randn(16)).astype(np.float32), name="var")

        # Create ConvTranspose node
        convt_node = helper.make_node(
            "ConvTranspose",
            ["input", "weights"],
            ["convt_output"],
            kernel_shape=[3, 3],
            strides=[2, 2],
            output_padding=[1, 1],
            pads=[1, 1, 1, 1],
        )

        # Create BatchNormalization node
        bn_node = helper.make_node(
            "BatchNormalization",
            ["convt_output", "scale", "bias", "mean", "var"],
            ["output"],
            epsilon=1e-5,
        )

        graph = helper.make_graph(
            [convt_node, bn_node],
            "convtransposebn-test",
            [input_tensor],
            [output_tensor],
            initializer=[weights, scale, bias, mean, var],
        )

        model = helper.make_model(graph, producer_name="onnxslim-test")
        model.opset_import[0].version = 11

        model.ir_version = 7
        # Test with onnxslim optimization
        input_data = np.random.randn(1, 3, 224, 224).astype(np.float32)

        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
            onnx.save(model, f.name)
            original_output = run_onnx(f.name, {"input": input_data})

            # Optimize the model
            optimized_model = onnxslim.slim(model)
            onnx.save(optimized_model, f.name)
            optimized_output = run_onnx(f.name, {"input": input_data})

            # Check that the outputs are the same
            np.testing.assert_allclose(original_output["output"], optimized_output["output"], rtol=1e-2, atol=1e-5)

            # Check that the nodes were fused
            self.assertLess(len(optimized_model.graph.node), len(model.graph.node))

        os.unlink(f.name)

    def test_gemm_pattern(self):
        # Test the MatMulAdd pattern matcher
        matcher = MatMulAddPatternMatcher(1)
        self.assertTrue(hasattr(matcher, "match"))
        self.assertTrue(hasattr(matcher, "rewrite"))

        # Create a model with MatMul + Add pattern
        input_tensor = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 512])
        output_tensor = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 256])

        # Create weights and bias
        weights = numpy_helper.from_array(np.random.randn(512, 256).astype(np.float32), name="weights")
        bias = numpy_helper.from_array(np.random.randn(256).astype(np.float32), name="bias")

        # Create MatMul node
        matmul_node = helper.make_node(
            "MatMul",
            ["input", "weights"],
            ["matmul_output"],
        )

        # Create Add node
        add_node = helper.make_node(
            "Add",
            ["matmul_output", "bias"],
            ["output"],
        )

        graph = helper.make_graph(
            [matmul_node, add_node], "gemm-test", [input_tensor], [output_tensor], initializer=[weights, bias]
        )

        model = helper.make_model(graph, producer_name="onnxslim-test")
        model.opset_import[0].version = 11

        model.ir_version = 7
        # Test with onnxslim optimization
        input_data = np.random.randn(1, 512).astype(np.float32)

        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
            onnx.save(model, f.name)
            original_output = run_onnx(f.name, {"input": input_data})

            # Optimize the model
            optimized_model = onnxslim.slim(model)
            onnx.save(optimized_model, f.name)
            optimized_output = run_onnx(f.name, {"input": input_data})

            # Check that the outputs are the same
            np.testing.assert_allclose(original_output["output"], optimized_output["output"], rtol=1e-5)

        os.unlink(f.name)

    def test_padconv_pattern(self):
        # Test the PadConv pattern matcher
        matcher = PadConvMatcher(1)
        self.assertTrue(hasattr(matcher, "match"))
        self.assertTrue(hasattr(matcher, "rewrite"))

        # Create a model with Pad + Conv pattern
        input_tensor = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 224, 224])
        output_tensor = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 16, 224, 224])

        # Create weights for Conv
        weights = numpy_helper.from_array(np.random.randn(16, 3, 3, 3).astype(np.float32), name="weights")

        # Create pads for Pad
        pads = numpy_helper.from_array(np.array([0, 0, 1, 1, 0, 0, 1, 1], dtype=np.int64), name="pads")

        # Create constant value for Pad
        constant_value = numpy_helper.from_array(np.array(0, dtype=np.float32), name="constant_value")

        # Create Pad node
        pad_node = helper.make_node(
            "Pad",
            ["input", "pads", "constant_value"],
            ["pad_output"],
            mode="constant",
        )

        # Create Conv node
        conv_node = helper.make_node(
            "Conv",
            ["pad_output", "weights"],
            ["output"],
            kernel_shape=[3, 3],
            strides=[1, 1],
            pads=[0, 0, 0, 0],
        )

        graph = helper.make_graph(
            [pad_node, conv_node],
            "padconv-test",
            [input_tensor],
            [output_tensor],
            initializer=[weights, pads, constant_value],
        )

        model = helper.make_model(graph, producer_name="onnxslim-test")
        model.opset_import[0].version = 11

        model.ir_version = 7
        # Test with onnxslim optimization
        input_data = np.random.randn(1, 3, 224, 224).astype(np.float32)

        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
            onnx.save(model, f.name)
            original_output = run_onnx(f.name, {"input": input_data})

            # Optimize the model
            optimized_model = onnxslim.slim(model)
            onnx.save(optimized_model, f.name)
            optimized_output = run_onnx(f.name, {"input": input_data})

            # Check that the outputs are the same
            np.testing.assert_allclose(original_output["output"], optimized_output["output"], rtol=1e-5)

        os.unlink(f.name)

    def test_reduce_pattern(self):
        # Test the Reduce pattern matcher
        matcher = ReducePatternMatcher(1)
        self.assertTrue(hasattr(matcher, "match"))
        self.assertTrue(hasattr(matcher, "rewrite"))

    def test_reduce_pattern_no_axes_input(self):
        # Test the Reduce pattern matcher without axes input
        input_tensor = helper.make_tensor_value_info("input", TensorProto.FLOAT, [2, 3, 4])
        output_tensor = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1])
        unsqueeze_axes = numpy_helper.from_array(np.array([0], dtype=np.int64), name="unsqueeze_axes")

        reduce_node = helper.make_node("ReduceSum", ["input"], ["reduce_output"], keepdims=0)
        unsqueeze_node = helper.make_node("Unsqueeze", ["reduce_output", "unsqueeze_axes"], ["output"])

        graph = helper.make_graph(
            [reduce_node, unsqueeze_node],
            "reduce-no-axes-test",
            [input_tensor],
            [output_tensor],
            initializer=[unsqueeze_axes],
        )
        model = helper.make_model(graph, producer_name="onnxslim-test")
        model.opset_import[0].version = 13

        model.ir_version = 7
        onnxslim.slim(model)

    def test_reduce_pattern_opset11(self):
        # ReduceSum/Unsqueeze fusion at opset 11: axes carried as node attributes.
        input_tensor = helper.make_tensor_value_info("input", TensorProto.FLOAT, [2, 3, 4])
        output_tensor = helper.make_tensor_value_info("output", TensorProto.FLOAT, [2, 3, 1])

        reduce_node = helper.make_node(
            "ReduceSum", ["input"], ["reduce_output"], axes=[-1], keepdims=0
        )
        unsqueeze_node = helper.make_node(
            "Unsqueeze", ["reduce_output"], ["output"], axes=[-1]
        )

        graph = helper.make_graph(
            [reduce_node, unsqueeze_node],
            "reduce-opset11-test",
            [input_tensor],
            [output_tensor],
        )
        model = helper.make_model(graph, producer_name="onnxslim-test")
        model.opset_import[0].version = 11
        model.ir_version = 7

        input_data = np.random.randn(2, 3, 4).astype(np.float32)
        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
            onnx.save(model, f.name)
            original_output = run_onnx(f.name, {"input": input_data})

            optimized_model = onnxslim.slim(model)
            onnx.save(optimized_model, f.name)
            optimized_output = run_onnx(f.name, {"input": input_data})

            np.testing.assert_allclose(
                original_output["output"], optimized_output["output"], rtol=1e-5
            )
            # Reduce + Unsqueeze should fuse into a single ReduceSum with keepdims=1.
            self.assertLess(len(optimized_model.graph.node), len(model.graph.node))
            op_types = [n.op_type for n in optimized_model.graph.node]
            self.assertIn("ReduceSum", op_types)
            self.assertNotIn("Unsqueeze", op_types)
        os.unlink(f.name)

    def test_reduce_pattern_opset13_with_axes(self):
        # ReduceSum/Unsqueeze fusion at opset 13: axes carried as Constant inputs.
        input_tensor = helper.make_tensor_value_info("input", TensorProto.FLOAT, [2, 3, 4])
        output_tensor = helper.make_tensor_value_info("output", TensorProto.FLOAT, [2, 3, 1])
        reduce_axes = numpy_helper.from_array(np.array([-1], dtype=np.int64), name="reduce_axes")
        unsqueeze_axes = numpy_helper.from_array(np.array([-1], dtype=np.int64), name="unsqueeze_axes")

        reduce_node = helper.make_node(
            "ReduceSum", ["input", "reduce_axes"], ["reduce_output"], keepdims=0
        )
        unsqueeze_node = helper.make_node(
            "Unsqueeze", ["reduce_output", "unsqueeze_axes"], ["output"]
        )

        graph = helper.make_graph(
            [reduce_node, unsqueeze_node],
            "reduce-opset13-test",
            [input_tensor],
            [output_tensor],
            initializer=[reduce_axes, unsqueeze_axes],
        )
        model = helper.make_model(graph, producer_name="onnxslim-test")
        model.opset_import[0].version = 13
        model.ir_version = 7

        input_data = np.random.randn(2, 3, 4).astype(np.float32)
        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
            onnx.save(model, f.name)
            original_output = run_onnx(f.name, {"input": input_data})

            optimized_model = onnxslim.slim(model)
            onnx.save(optimized_model, f.name)
            optimized_output = run_onnx(f.name, {"input": input_data})

            np.testing.assert_allclose(
                original_output["output"], optimized_output["output"], rtol=1e-5
            )
            self.assertLess(len(optimized_model.graph.node), len(model.graph.node))
            op_types = [n.op_type for n in optimized_model.graph.node]
            self.assertIn("ReduceSum", op_types)
            self.assertNotIn("Unsqueeze", op_types)
        os.unlink(f.name)

    def test_gelu_pattern(self):
        # Test the Gelu pattern matcher
        matcher = GeluPatternMatcher(1)
        self.assertTrue(hasattr(matcher, "match"))
        self.assertTrue(hasattr(matcher, "rewrite"))

        import torch
        import torch.nn as nn

        # Define a simple model with GELU activation
        class GeluModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.gelu = nn.GELU()

            def forward(self, x):
                return self.gelu(x)

        # Create model instance
        model = GeluModel()
        model.eval()  # Set to evaluation mode

        # Create dummy input
        dummy_input = torch.randn(1, 512, dtype=torch.float32)
        input_data = dummy_input.numpy()

        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
            # Export the model to ONNX
            torch.onnx.export(
                model,
                dummy_input,
                f.name,
                export_params=True,
                opset_version=14,
                input_names=["input"],
                output_names=["output"],
                dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
                dynamo=False,
            )
            # Load the ONNX model
            onnx_model = onnx.load(f.name)
            original_node_count = len(onnx_model.graph.node)

            # Optimize the model with onnxslim
            optimized_model = onnxslim.slim(onnx_model)

            # Check that optimization occurred or model is unchanged
            # (PyTorch may export GELU differently depending on version)
            self.assertLessEqual(len(optimized_model.graph.node), original_node_count)

        os.unlink(f.name)

    @staticmethod
    def _build_rmsnorm_model(opset, square, inverse, input_shape=("batch", "seq", 8), expanded=None):
        """Build a decomposed RMSNorm model; `expanded` names a scalar constant to reshape to [1, 1, 1]."""
        dim = input_shape[-1]
        weight = np.random.default_rng(1).standard_normal(dim).astype(np.float32)
        initializers = {"weight": weight, "eps": np.float32(1e-6), "two": np.float32(2), "one": np.float32(1)}
        if expanded:
            initializers[expanded] = initializers[expanded].reshape(1, 1, 1)
        output_shape = [1, *input_shape] if expanded else list(input_shape)
        nodes = [
            helper.make_node("Mul", ["x", "x"], ["sq"])
            if square == "Mul"
            else helper.make_node("Pow", ["x", "two"], ["sq"])
        ]
        if opset >= 18:
            initializers["axes"] = np.array([-1], dtype=np.int64)
            nodes.append(helper.make_node("ReduceMean", ["sq", "axes"], ["mean"]))
        else:
            nodes.append(helper.make_node("ReduceMean", ["sq"], ["mean"], axes=[-1]))
        nodes += [
            helper.make_node("Add", ["mean", "eps"], ["add"]),
            helper.make_node("Sqrt", ["add"], ["rms"]),
        ]
        if inverse == "Div":
            nodes.append(helper.make_node("Div", ["x", "rms"], ["norm"]))
        else:
            if inverse == "Reciprocal":
                nodes.append(helper.make_node("Reciprocal", ["rms"], ["inv"]))
            else:
                nodes.append(helper.make_node("Div", ["one", "rms"], ["inv"]))
            nodes.append(helper.make_node("Mul", ["x", "inv"], ["norm"]))
        nodes.append(helper.make_node("Mul", ["weight", "norm"], ["y"]))
        graph = helper.make_graph(
            nodes,
            "rmsnorm",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, list(input_shape))],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, output_shape)],
            [numpy_helper.from_array(np.asarray(v), name=k) for k, v in initializers.items()],
        )
        return helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)], ir_version=10)

    @unittest.skipUnless(onnx.defs.has("RMSNormalization"), "RMSNormalization requires ONNX with opset >= 23")
    def test_rmsnorm_pattern(self):
        rng = np.random.default_rng(0)
        x = rng.standard_normal((2, 3, 8)).astype(np.float32)

        for square in ("Mul", "Pow"):
            for inverse in ("Div", "Reciprocal", "OneDiv"):
                with self.subTest(square=square, inverse=inverse):
                    model = self._build_rmsnorm_model(23, square, inverse)
                    slimmed = onnxslim.slim(model)
                    self.assertEqual([node.op_type for node in slimmed.graph.node], ["RMSNormalization"])
                    onnx.checker.check_model(slimmed, full_check=True)
                    expected = ReferenceEvaluator(model).run(None, {"x": x})[0]
                    actual = ReferenceEvaluator(slimmed).run(None, {"x": x})[0]
                    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)

        # RMSNormalization does not exist before opset 23
        slimmed = onnxslim.slim(self._build_rmsnorm_model(22, "Mul", "Div"))
        self.assertNotIn("RMSNormalization", [node.op_type for node in slimmed.graph.node])

    @unittest.skipUnless(onnx.defs.has("RMSNormalization"), "RMSNormalization requires ONNX with opset >= 23")
    def test_rmsnorm_pattern_keeps_rank_expanding_constants(self):
        x = np.random.default_rng(0).standard_normal((2, 4)).astype(np.float32)
        cases = (("Pow", "Div", "two"), ("Mul", "OneDiv", "one"), ("Mul", "Div", "eps"))
        for square, inverse, expanded in cases:
            with self.subTest(expanded=expanded):
                model = self._build_rmsnorm_model(23, square, inverse, input_shape=(2, 4), expanded=expanded)
                slimmed = onnxslim.slim(model)
                self.assertNotIn("RMSNormalization", [node.op_type for node in slimmed.graph.node])
                onnx.checker.check_model(slimmed, full_check=True)
                expected = ReferenceEvaluator(model).run(None, {"x": x})[0]
                actual = ReferenceEvaluator(slimmed).run(None, {"x": x})[0]
                self.assertEqual(actual.shape, expected.shape)
                np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)

    def test_concat_reshape_pattern(self):
        # Test the ConcatReshape pattern matcher
        matcher = ConcatReshapeMatcher(1)
        self.assertTrue(hasattr(matcher, "match"))
        self.assertTrue(hasattr(matcher, "rewrite"))

    def test_rejected_gemm_keeps_initializers_lazy(self):
        """A bias that cannot broadcast to the flat Gemm must not cause weight reads."""
        from unittest.mock import patch

        import onnxslim.third_party.onnx_graphsurgeon as gs
        from onnxslim.third_party.onnx_graphsurgeon.ir.tensor import LazyValues

        graph = helper.make_graph(
            [
                helper.make_node("MatMul", ["x", "weight"], ["product"]),
                helper.make_node("Add", ["product", "bias"], ["y"]),
            ],
            "unfusable-gemm",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3, 4])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 3, 5])],
            [
                numpy_helper.from_array(np.ones((4, 5), dtype=np.float32), "weight"),
                numpy_helper.from_array(np.ones((1, 3, 5), dtype=np.float32), "bias"),
            ],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)], ir_version=7)
        add = gs.import_onnx(model).nodes[-1]
        matcher = MatMulAddPatternMatcher(1)
        with patch.object(LazyValues, "load", autospec=True, side_effect=LazyValues.load) as load:
            self.assertTrue(matcher.match(add))
            self.assertEqual(matcher.rewrite(opset=14), {})
            load.assert_not_called()

    def test_gemm_3d_pattern(self):
        # Test the MatMulAdd pattern matcher with 3D input
        matcher = MatMulAddPatternMatcher(1)
        self.assertTrue(hasattr(matcher, "match"))
        self.assertTrue(hasattr(matcher, "rewrite"))

        import torch
        import torch.nn as nn

        # Define a simple model with MatMul + Add (GEMM) with 3D input
        class GemmModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(512, 256, bias=False)
                self.bias = nn.Parameter(torch.randn(256, dtype=torch.float32))

            def forward(self, x):
                return self.linear(x) + self.bias

        # Create model instance
        model = GemmModel()
        model.eval()  # Set to evaluation mode

        # Create 3D dummy input (batch_size, sequence_length, hidden_size)
        dummy_input = torch.randn(2, 10, 512, dtype=torch.float32)
        input_data = dummy_input.numpy()

        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
            # Export the model to ONNX
            torch.onnx.export(
                model,
                dummy_input,
                f.name,
                export_params=True,
                opset_version=14,
                input_names=["input"],
                output_names=["output"],
                dynamo=False,
            )
            # Run the original model
            original_output = run_onnx(f.name, {"input": input_data})

            # Load the ONNX model
            onnx_model = onnx.load(f.name)

            # Optimize the model with onnxslim
            optimized_model = onnxslim.slim(onnx_model)
            onnx.save(optimized_model, f.name)
            optimized_output = run_onnx(f.name, {"input": input_data})
            # Check that the outputs are the same
            np.testing.assert_allclose(original_output["output"], optimized_output["output"], atol=1e-5)

            # Check that optimization occurred (nodes were fused)
            self.assertLessEqual(len(onnx_model.graph.node), len(optimized_model.graph.node))

        os.unlink(f.name)

    def test_gemm_reshape_add_pattern(self):
        # Test the MatMulAdd pattern matcher with 3D input
        matcher = GemmAddPatternMatcher(1)
        self.assertTrue(hasattr(matcher, "match"))
        self.assertTrue(hasattr(matcher, "rewrite"))

        import torch
        import torch.nn as nn

        class LinearReshapeAddModel(nn.Module):
            def __init__(self, in_features=8, out_features=4, seq_len=3):
                super().__init__()
                self.linear = nn.Linear(in_features, out_features)
                self.seq_len = seq_len
                # Bias that doesn't match Gemm’s (N,) — e.g., shaped (1, seq_len, out_features)
                self.extra_bias = nn.Parameter(torch.randn(1, seq_len, out_features))

            def forward(self, x):
                # x: [B, seq_len, in_features]
                y = self.linear(x)  # → [B, seq_len, out_features]
                y = y.reshape(x.shape[0], self.seq_len, -1)
                y = y + self.extra_bias  # problematic Add (broadcasts across batch)
                return y

        # Create model instance
        model = LinearReshapeAddModel()
        model.eval()  # Set to evaluation mode

        dummy_input = torch.randn(2, 3, 8, dtype=torch.float32)
        input_data = dummy_input.numpy()

        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
            # Export the model to ONNX
            torch.onnx.export(
                model,
                dummy_input,
                f.name,
                export_params=True,
                opset_version=14,
                input_names=["input"],
                output_names=["output"],
                dynamo=False,
            )
            # Run the original model
            original_output = run_onnx(f.name, {"input": input_data})

            # Load the ONNX model
            onnx_model = onnx.load(f.name)

            # Optimize the model with onnxslim
            optimized_model = onnxslim.slim(onnx_model)
            onnx.save(optimized_model, f.name)
            optimized_output = run_onnx(f.name, {"input": input_data})
            # Check that the outputs are the same
            np.testing.assert_allclose(original_output["output"], optimized_output["output"], atol=1e-5)

        os.unlink(f.name)

    def test_gemm_reshape_add_pattern_fusable(self):
        # Test the MatMulAdd pattern matcher with 3D input
        matcher = GemmAddPatternMatcher(1)
        self.assertTrue(hasattr(matcher, "match"))
        self.assertTrue(hasattr(matcher, "rewrite"))

        import torch
        import torch.nn as nn

        class LinearReshapeAddFusable(nn.Module):
            def __init__(self, in_features=8, out_features=4, seq_len=3):
                super().__init__()
                self.linear = nn.Linear(in_features, out_features)
                self.seq_len = seq_len
                # Bias is broadcastable to (B, seq_len, out_features)
                # Shape (1, 1, out_features) is safe
                self.extra_bias = nn.Parameter(torch.randn(1, 1, out_features))

            def forward(self, x):
                # x: [B, seq_len, in_features]
                y = self.linear(x)  # → [B, seq_len, out_features]
                y = y.reshape(x.shape[0], self.seq_len, -1)
                y = y + self.extra_bias  # broadcastable along (B, seq_len)
                return y

        # Create model instance
        model = LinearReshapeAddFusable()
        model.eval()  # Set to evaluation mode

        dummy_input = torch.randn(2, 3, 8, dtype=torch.float32)
        input_data = dummy_input.numpy()

        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
            # Export the model to ONNX
            torch.onnx.export(
                model,
                dummy_input,
                f.name,
                export_params=True,
                opset_version=14,
                input_names=["input"],
                output_names=["output"],
                dynamo=False,
            )
            # Run the original model
            original_output = run_onnx(f.name, {"input": input_data})

            # Load the ONNX model
            onnx_model = onnx.load(f.name)

            # Optimize the model with onnxslim
            optimized_model = onnxslim.slim(onnx_model)
            onnx.save(optimized_model, f.name)
            optimized_output = run_onnx(f.name, {"input": input_data})
            # Check that the outputs are the same
            np.testing.assert_allclose(original_output["output"], optimized_output["output"], atol=1e-5)

        os.unlink(f.name)

    def test_gemm_reshape_mul_preserves_broadcasting_and_other_users(self):
        import onnxruntime as ort

        input_data = np.array([[1, 2], [3, 4]], dtype=np.float32)
        weight = np.array([[1, 2], [3, 4], [5, 6]], dtype=np.float32)
        bias = np.array([1, -2, 3], dtype=np.float32)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL

        def run(model):
            session = ort.InferenceSession(
                model.SerializeToString(), options, providers=["CPUExecutionProvider"]
            )
            return session.run(None, {"input": input_data})

        cases = (
            ((2, 3, 1), [2, 3, 5], False, True),
            ((1, 2, 3), [2, 3, 5], False, False),
            ((2, 3, 1), 2, False, False),
            ((1, 2, 3), [2, 3, 5], True, True),
        )
        for reshape, scale, shared, keep_mul in cases:
            with self.subTest(reshape=reshape, scale=scale, shared=shared):
                scale = np.asarray(scale, dtype=np.float32)
                output_shape = np.broadcast_shapes(reshape, scale.shape)
                outputs = [helper.make_tensor_value_info("output", TensorProto.FLOAT, output_shape)]
                if shared:
                    outputs.append(helper.make_tensor_value_info("gemm_out", TensorProto.FLOAT, [2, 3]))
                graph = helper.make_graph(
                    [
                        helper.make_node("Gemm", ["input", "weight", "bias"], ["gemm_out"], transB=1),
                        helper.make_node("Reshape", ["gemm_out", "shape"], ["reshape_out"]),
                        helper.make_node("Mul", ["reshape_out", "scale"], ["output"]),
                    ],
                    "gemm-reshape-mul-broadcast",
                    [helper.make_tensor_value_info("input", TensorProto.FLOAT, [2, 2])],
                    outputs,
                    initializer=[
                        numpy_helper.from_array(weight, "weight"),
                        numpy_helper.from_array(bias, "bias"),
                        numpy_helper.from_array(np.asarray(reshape, dtype=np.int64), "shape"),
                        numpy_helper.from_array(scale, "scale"),
                    ],
                )
                model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=7)
                expected = run(model)
                optimized = onnxslim.slim(model)
                onnx.checker.check_model(optimized)
                actual = run(optimized)
                self.assertEqual(len(actual), len(expected))
                for result, reference in zip(actual, expected):
                    self.assertEqual(result.shape, reference.shape)
                    np.testing.assert_allclose(result, reference)
                self.assertEqual(any(node.op_type == "Mul" for node in optimized.graph.node), keep_mul)

    def test_gemm_reshape_mul_keeps_weights_shared_with_another_node(self):
        import onnxruntime as ort

        input_data = np.ones((2, 4), dtype=np.float32)
        weight = np.arange(12, dtype=np.float32).reshape(3, 4)
        graph = helper.make_graph(
            [
                helper.make_node("Gemm", ["input", "weight"], ["gemm_out"], transB=1),
                helper.make_node("Reshape", ["gemm_out", "shape"], ["reshape_out"]),
                helper.make_node("Mul", ["reshape_out", "scale"], ["output"]),
                helper.make_node("Relu", ["gemm_out"], ["relu_out"]),
            ],
            "gemm-reshape-mul-shared",
            [helper.make_tensor_value_info("input", TensorProto.FLOAT, [2, 4])],
            [
                helper.make_tensor_value_info("output", TensorProto.FLOAT, [2, 3]),
                helper.make_tensor_value_info("relu_out", TensorProto.FLOAT, [2, 3]),
            ],
            initializer=[
                numpy_helper.from_array(weight, "weight"),
                numpy_helper.from_array(np.array([2, 3], dtype=np.int64), "shape"),
                numpy_helper.from_array(np.array([2, 3, 4], dtype=np.float32), "scale"),
            ],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=7)

        def run(model):
            session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
            return session.run(None, {"input": input_data})

        for result, reference in zip(run(onnxslim.slim(model)), run(model)):
            np.testing.assert_allclose(result, reference)

    def test_gemm_mul_uses_schema_default_attributes(self):
        input_tensor = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3])
        output_tensor = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3])

        weight = numpy_helper.from_array(np.eye(3, dtype=np.float32), name="weight")
        bias = numpy_helper.from_array(np.zeros(3, dtype=np.float32), name="bias")
        shape = numpy_helper.from_array(np.array([1, 3], dtype=np.int64), name="shape")
        scale = numpy_helper.from_array(np.ones(3, dtype=np.float32), name="scale")

        gemm_node = helper.make_node(
            "Gemm",
            ["input", "weight", "bias"],
            ["gemm_output"],
            name="gemm_without_explicit_default_attrs",
        )
        reshape_node = helper.make_node("Reshape", ["gemm_output", "shape"], ["reshape_output"])
        mul_node = helper.make_node("Mul", ["reshape_output", "scale"], ["output"])

        graph = helper.make_graph(
            [gemm_node, reshape_node, mul_node],
            "gemm-default-attrs-test",
            [input_tensor],
            [output_tensor],
            initializer=[weight, bias, shape, scale],
        )
        model = helper.make_model(graph, producer_name="onnxslim-test")
        model.opset_import[0].version = 13
        model.ir_version = 7
        onnx.checker.check_model(model)

        optimized_model = onnxslim.slim(model, model_check=False)

        self.assertIsInstance(optimized_model, onnx.ModelProto)


if __name__ == "__main__":
    unittest.main()
