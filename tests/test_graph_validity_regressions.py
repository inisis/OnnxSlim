import tempfile
import unittest

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import sympy
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator
from utils import run_onnx

import onnxslim
import onnxslim.third_party.onnx_graphsurgeon as gs
from onnxslim.core.pattern.elimination.slice import SlicePatternMatcher


def make_model(name, nodes, inputs, outputs, initializers, opset=13):
    graph = helper.make_graph(
        nodes,
        name,
        [helper.make_tensor_value_info(tensor_name, TensorProto.FLOAT, shape) for tensor_name, shape in inputs],
        [helper.make_tensor_value_info(tensor_name, dtype, shape) for tensor_name, dtype, shape in outputs],
        [numpy_helper.from_array(value, tensor_name) for tensor_name, value in initializers.items()],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    model.ir_version = 7
    return model


class TestGraphValidityRegressions(unittest.TestCase):
    def assert_slim_preserves(self, model, feeds, *, full_check=True):
        onnx.checker.check_model(model, full_check=full_check)
        with tempfile.NamedTemporaryFile(suffix=".onnx") as model_file:
            onnx.save(model, model_file.name)
            expected = run_onnx(model_file.name, feeds)
            optimized = onnxslim.slim(model)
            onnx.checker.check_model(optimized, full_check=full_check)
            onnx.save(optimized, model_file.name)
            actual = run_onnx(model_file.name, feeds)

        self.assertEqual(expected.keys(), actual.keys())
        for name in expected:
            np.testing.assert_allclose(expected[name], actual[name], rtol=1e-5, atol=1e-6)
        return optimized

    def test_concat_keeps_constant_empty_on_another_axis(self):
        """A zero batch does not make the constant's three channels redundant."""
        for axis in (1, -1):
            with self.subTest(axis=axis):
                model = make_model(
                    "concat-empty-batch",
                    [helper.make_node("Concat", ["X", "C"], ["Y"], axis=axis)],
                    [("X", [0, 2])],
                    [("Y", TensorProto.FLOAT, [0, 5])],
                    {"C": np.empty((0, 3), dtype=np.float32)},
                )
                self.assert_slim_preserves(model, {"X": np.empty((0, 2), dtype=np.float32)})

    def test_pad_conv_respects_explicit_axes(self):
        # Pad can specify just the spatial axes or list width before height.
        shape = [1, 1, 2, 3]
        feeds = {"X": np.arange(1, 7, dtype=np.float32).reshape(shape)}
        for axes, pads in (([3, 2], [0, 0, 1, 1]), ([0, 1, 3, 2], [0, 0, 1, 0, 0, 0, 0, 1])):
            with self.subTest(axes=axes):
                model = make_model(
                    "pad-conv-explicit-axes",
                    [
                        helper.make_node("Pad", ["X", "pads", "", "axes"], ["P"]),
                        helper.make_node("Conv", ["P", "W"], ["Y"]),
                    ],
                    [("X", shape)],
                    [("Y", TensorProto.FLOAT, [1, 1, 3, 4])],
                    {
                        "W": np.ones((1, 1, 1, 1), dtype=np.float32),
                        "pads": np.array(pads, dtype=np.int64),
                        "axes": np.array(axes, dtype=np.int64),
                    },
                    opset=18,
                )
                self.assert_slim_preserves(model, feeds)

    def test_conv_mul_only_folds_channel_scales(self):
        # Width equals the channel count. A length-two vector scales columns,
        # while a [2, 1, 1] tensor scales channels under ONNX broadcasting.
        shape = [1, 2, 1, 2]
        feeds = {"X": np.arange(1, 5, dtype=np.float32).reshape(shape)}
        for op in ("Conv", "ConvTranspose"):
            for scale_shape in ((2,), (2, 1, 1)):
                with self.subTest(op=op, scale_shape=scale_shape):
                    model = make_model(
                        "conv-mul-broadcast",
                        [
                            helper.make_node(op, ["X", "W"], ["C"]),
                            helper.make_node("Mul", ["C", "scale"], ["Y"]),
                        ],
                        [("X", shape)],
                        [("Y", TensorProto.FLOAT, shape)],
                        {
                            "W": np.ones((2, 2, 1, 1), dtype=np.float32),
                            "scale": np.array([2, 3], dtype=np.float32).reshape(scale_shape),
                        },
                    )
                    optimized = self.assert_slim_preserves(model, feeds)
                    self.assertEqual(len(optimized.graph.node), 2 if scale_shape == (2,) else 1)

    def test_concat_reshape_keeps_zero_extent_semantics(self):
        import onnxruntime as ort

        # Compare the transformation itself, not ORT's independent rewrites.
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL

        def run_model(model, feeds):
            session = ort.InferenceSession(
                model.SerializeToString(), options, providers=["CPUExecutionProvider"]
            )
            return session.run(None, {value.name: feeds[value.name] for value in session.get_inputs()})[0]

        cases = (
            # A copied symbolic dimension can be zero at runtime.
            ([2, "width"], (2, 0), [2, "width"], 0, False),
            # A literal zero cannot coexist with a newly introduced -1.
            ([0, 6], (0, 6), [2, 0], 1, False),
            # Copying a statically positive dimension still permits fusion.
            ([2, 3], (2, 3), [2, 3], 0, True),
        )
        for input_shape, concrete_shape, output_shape, allowzero, fused in cases:
            with self.subTest(input_shape=input_shape, allowzero=allowzero):
                model = make_model(
                    "concat-reshape-zero",
                    [
                        helper.make_node("Concat", ["dimension", "zero"], ["shape"], axis=0),
                        helper.make_node("Reshape", ["X", "shape"], ["Y"], allowzero=allowzero),
                    ],
                    [("X", input_shape)],
                    [("Y", TensorProto.FLOAT, output_shape)],
                    {"zero": np.array([0], dtype=np.int64)},
                    opset=14,
                )
                model.graph.input.append(helper.make_tensor_value_info("dimension", TensorProto.INT64, [1]))
                feeds = {
                    "X": np.arange(np.prod(concrete_shape), dtype=np.float32).reshape(concrete_shape),
                    "dimension": np.array([2], dtype=np.int64),
                }
                onnx.checker.check_model(model, full_check=True)
                expected = run_model(model, feeds)
                optimized = onnxslim.slim(model)
                onnx.checker.check_model(optimized, full_check=True)
                np.testing.assert_array_equal(run_model(optimized, feeds), expected)
                self.assertEqual(any(node.op_type == "Concat" for node in optimized.graph.node), not fused)

    def test_consecutive_reshape_keeps_zero_copy_semantics(self):
        model = make_model(
            "reshape-zero-copy",
            [
                helper.make_node("Reshape", ["X", "shape1"], ["R"]),
                helper.make_node("Reshape", ["R", "shape2"], ["Y"]),
            ],
            [("X", [2, 3])],
            [("Y", TensorProto.FLOAT, [3, 2])],
            {
                "shape1": np.array([3, 2], dtype=np.int64),
                "shape2": np.array([0, -1], dtype=np.int64),
            },
        )
        self.assert_slim_preserves(model, {"X": np.arange(6, dtype=np.float32).reshape(2, 3)})

    def test_consecutive_slice_normalizes_negative_axes_before_merging(self):
        model = make_model(
            "slice-negative-axis-alias",
            [
                helper.make_node("Slice", ["X", "begin0", "end0", "axis0", "step"], ["S"]),
                helper.make_node("Slice", ["S", "begin1", "end1", "axis1", "step"], ["Y"]),
            ],
            [("X", [4, 4])],
            [("Y", TensorProto.FLOAT, [4, 2])],
            {
                "begin0": np.array([1], dtype=np.int64),
                "end0": np.array([4], dtype=np.int64),
                "axis0": np.array([1], dtype=np.int64),
                "begin1": np.array([1], dtype=np.int64),
                "end1": np.array([3], dtype=np.int64),
                "axis1": np.array([-1], dtype=np.int64),
                "step": np.array([1], dtype=np.int64),
            },
        )
        optimized = self.assert_slim_preserves(model, {"X": np.arange(16, dtype=np.float32).reshape(4, 4)})
        self.assertEqual(sum(node.op_type == "Slice" for node in optimized.graph.node), 2)

    def test_consecutive_slice_with_unknown_rank_rejects_negative_axes(self):
        for first_axis, second_axis in ((-1, 0), (0, -1)):
            input_tensor = gs.Variable("X", dtype=np.float32, shape=None)
            intermediate = gs.Variable("S", dtype=np.float32)
            output = gs.Variable("Y", dtype=np.float32)
            step = gs.Constant("step", np.array([1], dtype=np.int64))
            gs.Node(
                "Slice",
                inputs=[
                    input_tensor,
                    gs.Constant("begin0", np.array([0], dtype=np.int64)),
                    gs.Constant("end0", np.array([2], dtype=np.int64)),
                    gs.Constant("axis0", np.array([first_axis], dtype=np.int64)),
                    step,
                ],
                outputs=[intermediate],
            )
            second = gs.Node(
                "Slice",
                inputs=[
                    intermediate,
                    gs.Constant("begin1", np.array([0], dtype=np.int64)),
                    gs.Constant("end1", np.array([1], dtype=np.int64)),
                    gs.Constant("axis1", np.array([second_axis], dtype=np.int64)),
                    step,
                ],
                outputs=[output],
            )
            matcher = SlicePatternMatcher(1)
            self.assertTrue(matcher.match(second))
            self.assertEqual(matcher.rewrite(), {})

    def test_slice_shape_inference_handles_empty_and_reverse_ranges(self):
        empty = make_model(
            "empty-slice",
            [helper.make_node("Slice", ["X", "starts", "ends", "axes", "steps"], ["Y"])],
            [("X", [1, 6, 10, 10])],
            [("Y", TensorProto.FLOAT, [1, 6, 0, 10])],
            {
                "starts": np.array([8], dtype=np.int64),
                "ends": np.array([1], dtype=np.int64),
                "axes": np.array([2], dtype=np.int64),
                "steps": np.array([1], dtype=np.int64),
            },
        )
        self.assert_slim_preserves(empty, {"X": np.ones((1, 6, 10, 10), dtype=np.float32)})

        reverse = make_model(
            "shape-slice-reverse",
            [
                helper.make_node("Shape", ["X"], ["S"], start=1, end=3),
                helper.make_node("Slice", ["S", "starts", "ends", "axes", "steps"], ["Y"]),
            ],
            [("X", [2, 3, 4])],
            [("Y", TensorProto.INT64, [2])],
            {
                "starts": np.array([1], dtype=np.int64),
                "ends": np.array([-3], dtype=np.int64),
                "axes": np.array([0], dtype=np.int64),
                "steps": np.array([-1], dtype=np.int64),
            },
            opset=15,
        )
        self.assert_slim_preserves(reverse, {"X": np.ones((2, 3, 4), dtype=np.float32)})

    def test_resize_scale_shape_uses_floor(self):
        model = make_model(
            "resize-floor",
            [helper.make_node("Resize", ["X", "", "scales"], ["Y"], mode="nearest")],
            [("X", [2, 3])],
            [("Y", TensorProto.FLOAT, [2, 1])],
            {"scales": np.array([1.0, 0.5], dtype=np.float32)},
        )
        self.assert_slim_preserves(model, {"X": np.arange(6, dtype=np.float32).reshape(2, 3)})

    def test_resize_scale_shape_preserves_float32_product(self):
        for opset in (10, 13):
            with self.subTest(opset=opset):
                resize_inputs = ["X", "scales"] if opset == 10 else ["X", "", "scales"]
                model = make_model(
                    "resize-float32-product",
                    [helper.make_node("Resize", resize_inputs, ["Y"], mode="nearest")],
                    [("X", [1, 1, 27, 27])],
                    [("Y", TensorProto.FLOAT, [1, 1, 14, 14])],
                    {
                        "scales": np.array([1, 1, 14 / 27, 14 / 27], dtype=np.float32),
                    },
                    opset=opset,
                )
                # Newer ONNX/ORT shape inference computes 13 in double
                # precision, but ORT execution still produces 14 in float32.
                # Test Resize alone so a downstream Mul does not reject the
                # source during session creation. Use structural validation,
                # runtime output comparison, and an explicit metadata check.
                optimized = self.assert_slim_preserves(
                    model,
                    {"X": np.arange(729, dtype=np.float32).reshape(1, 1, 27, 27)},
                    full_check=False,
                )
                resized = optimized.graph.output[0]
                self.assertEqual([dim.dim_value for dim in resized.type.tensor_type.shape.dim], [1, 1, 14, 14])

    def test_overlapping_transpose_matches_preserve_shared_output(self):
        model = make_model(
            "overlapping-transposes",
            [
                helper.make_node("Transpose", ["X"], ["Y"], perm=[1, 0]),
                helper.make_node("Transpose", ["Y"], ["Z"], perm=[1, 0]),
                helper.make_node("Transpose", ["Y"], ["D"], perm=[1, 0]),
                helper.make_node("Transpose", ["Z"], ["A"], perm=[1, 0]),
            ],
            [("X", [2, 3])],
            [("A", TensorProto.FLOAT, [3, 2]), ("D", TensorProto.FLOAT, [2, 3])],
            {},
        )
        optimized = self.assert_slim_preserves(model, {"X": np.arange(6, dtype=np.float32).reshape(2, 3)})
        produced = {name for node in optimized.graph.node for name in node.output}
        self.assertTrue({"A", "D"}.issubset(produced))

    def test_reshape_shared_with_transpose_keeps_its_output(self):
        """A Transpose turned into a Reshape still reads the tensor that the other branch would fuse away."""
        model = make_model(
            "reshape-shared-with-transpose",
            [
                helper.make_node("Reshape", ["X", "shape"], ["R"]),
                helper.make_node("Reshape", ["R", "flat"], ["Y"]),
                helper.make_node("Transpose", ["R"], ["Z"], perm=[1, 0, 2]),
            ],
            [("X", [2, 3, 4])],
            [("Y", TensorProto.FLOAT, [24]), ("Z", TensorProto.FLOAT, [1, 6, 4])],
            {"shape": np.array([6, 1, 4], dtype=np.int64), "flat": np.array([-1], dtype=np.int64)},
        )
        self.assert_slim_preserves(model, {"X": np.arange(24, dtype=np.float32).reshape(2, 3, 4)})

    def test_conv_shared_with_transpose_keeps_its_output(self):
        model = make_model(
            "conv-shared-with-transpose",
            [
                helper.make_node("Conv", ["X", "W"], ["C"]),
                helper.make_node("Mul", ["C", "scale"], ["Y"]),
                helper.make_node("Transpose", ["C"], ["T"], perm=[1, 0, 2, 3]),
                helper.make_node("Reshape", ["T", "flat"], ["F"]),
                helper.make_node("Relu", ["F"], ["Z"]),
            ],
            [("X", [1, 2, 4, 4])],
            [("Y", TensorProto.FLOAT, [1, 3, 4, 4]), ("Z", TensorProto.FLOAT, [48])],
            {
                "W": np.arange(6, dtype=np.float32).reshape(3, 2, 1, 1),
                "scale": np.array([2, 3, 4], dtype=np.float32).reshape(1, 3, 1, 1),
                "flat": np.array([-1], dtype=np.int64),
            },
        )
        self.assert_slim_preserves(model, {"X": np.arange(32, dtype=np.float32).reshape(1, 2, 4, 4)})

    def test_folded_nodes_with_equal_inputs_are_unlinked(self):
        """Two folded Concat nodes compare equal, although the file lists the one with the longer input chain first."""
        model = make_model(
            "equal-folded-nodes",
            [
                helper.make_node("Shape", ["X1"], ["S1"]),
                helper.make_node("Slice", ["S1", "zero", "one"], ["B1"]),
                helper.make_node("Mul", ["B1", "one"], ["B1M"]),
                helper.make_node("Concat", ["B1M", "minus_one"], ["T1"], axis=0),
                helper.make_node("Shape", ["X2"], ["S2"]),
                helper.make_node("Slice", ["S2", "zero", "one"], ["B2"]),
                helper.make_node("Concat", ["B2", "minus_one"], ["T2"], axis=0),
                helper.make_node("Reshape", ["X1", "T1"], ["Y1"]),
                helper.make_node("Reshape", ["X2", "T2"], ["Y2"]),
            ],
            [("X1", [2, 3, 4]), ("X2", [2, 5, 6])],
            [("Y1", TensorProto.FLOAT, [2, 12]), ("Y2", TensorProto.FLOAT, [2, 30])],
            {
                "zero": np.array([0], dtype=np.int64),
                "one": np.array([1], dtype=np.int64),
                "minus_one": np.array([-1], dtype=np.int64),
            },
        )
        feeds = {
            "X1": np.arange(24, dtype=np.float32).reshape(2, 3, 4),
            "X2": np.arange(60, dtype=np.float32).reshape(2, 5, 6),
        }
        optimized = self.assert_slim_preserves(model, feeds)
        self.assertEqual([node.op_type for node in optimized.graph.node], ["Reshape", "Reshape"])

    def test_remove_input_equal_to_another_input(self):
        """Constants with the same values compare equal, remove() has to drop the one it was given."""
        first = gs.Constant("first", np.array([1], dtype=np.int64))
        second = gs.Constant("second", np.array([1], dtype=np.int64))
        node = gs.Node("Add", inputs=[first, second])

        node.inputs.remove(second)

        self.assertEqual([tensor.name for tensor in node.inputs], ["first"])
        self.assertEqual(len(first.outputs), 1)
        self.assertEqual(len(second.outputs), 0)
        with self.assertRaises(ValueError):
            node.inputs.remove(second)

    def test_gemm_folds_scale_or_offset_read_by_another_fusion(self):
        """The Mul/Add folded into Gemm is also the input of a fusion found earlier in the same pass."""
        for op in ("Mul", "Add"):
            with self.subTest(op=op):
                model = make_model(
                    "gemm-reshape-then-linear",
                    [
                        helper.make_node("Gemm", ["X", "W1", "B1"], ["G"], transB=1),
                        helper.make_node("Reshape", ["G", "shape"], ["R"]),
                        helper.make_node(op, ["R", "param"], ["P"]),
                        helper.make_node("MatMul", ["P", "W2"], ["M"]),
                        helper.make_node("Add", ["M", "B2"], ["Y"]),
                    ],
                    [("X", [2, 4])],
                    [("Y", TensorProto.FLOAT, [4, 2])],
                    {
                        "W1": np.arange(24, dtype=np.float32).reshape(6, 4) / 10,
                        "B1": np.arange(6, dtype=np.float32),
                        "shape": np.array([4, 3], dtype=np.int64),
                        "param": np.array(2, dtype=np.float32),
                        "W2": np.arange(6, dtype=np.float32).reshape(3, 2),
                        "B2": np.array([1, -1], dtype=np.float32),
                    },
                )
                model = onnx.shape_inference.infer_shapes(model)
                optimized = self.assert_slim_preserves(model, {"X": np.arange(8, dtype=np.float32).reshape(2, 4)})
                self.assertEqual([node.op_type for node in optimized.graph.node], ["Gemm", "Reshape", "Gemm"])

    def test_gemm_folds_scale_or_offset_that_is_output_and_read(self):
        """The Mul/Add folded into Gemm is a graph output that another node reads as well."""
        for op in ("Mul", "Add"):
            with self.subTest(op=op):
                model = make_model(
                    "gemm-reshape-output-with-reader",
                    [
                        helper.make_node("Gemm", ["X", "W", "B"], ["G"], transB=1),
                        helper.make_node("Reshape", ["G", "shape"], ["R"]),
                        helper.make_node(op, ["R", "param"], ["Y"]),
                        helper.make_node("Neg", ["Y"], ["Z"]),
                    ],
                    [("X", [2, 4])],
                    [("Y", TensorProto.FLOAT, [4, 3]), ("Z", TensorProto.FLOAT, [4, 3])],
                    {
                        "W": np.arange(24, dtype=np.float32).reshape(6, 4) / 10,
                        "B": np.arange(6, dtype=np.float32),
                        "shape": np.array([4, 3], dtype=np.int64),
                        "param": np.array(2, dtype=np.float32),
                    },
                )
                optimized = self.assert_slim_preserves(model, {"X": np.arange(8, dtype=np.float32).reshape(2, 4)})
                self.assertEqual([node.op_type for node in optimized.graph.node], ["Gemm", "Reshape", "Neg"])

    def test_reshape_as_shape_read_by_another_fusion(self):
        """Two merged Reshape nodes still read the Concat that is replaced by Shape in the same pass."""
        model = make_model(
            "reshape-then-reshape-as",
            [
                helper.make_node("Shape", ["Q"], ["S"]),
                helper.make_node("Gather", ["S", "zero"], ["G0"], axis=0),
                helper.make_node("Gather", ["S", "one"], ["G1"], axis=0),
                helper.make_node("Unsqueeze", ["G0", "axes"], ["U0"]),
                helper.make_node("Unsqueeze", ["G1", "axes"], ["U1"]),
                helper.make_node("Concat", ["U0", "U1"], ["C"], axis=0),
                helper.make_node("Reshape", ["X", "flat"], ["R"]),
                helper.make_node("Reshape", ["R", "C"], ["Y"]),
            ],
            [("X", ["a", "b"]), ("Q", ["c", "d"])],
            [("Y", TensorProto.FLOAT, [None, None])],
            {
                "zero": np.array(0, dtype=np.int64),
                "one": np.array(1, dtype=np.int64),
                "axes": np.array([0], dtype=np.int64),
                "flat": np.array([-1], dtype=np.int64),
            },
        )
        model = onnx.shape_inference.infer_shapes(model)
        feeds = {"X": np.arange(24, dtype=np.float32).reshape(4, 6), "Q": np.zeros((3, 8), dtype=np.float32)}
        optimized = self.assert_slim_preserves(model, feeds)
        self.assertEqual([node.op_type for node in optimized.graph.node], ["Shape", "Reshape"])

    def test_constant_folding_keeps_random_nodes(self):
        probs = np.full((1, 8), 0.5, dtype=np.float32)
        cases = [
            ("RandomNormal", [], {"shape": [1, 8]}, TensorProto.FLOAT, [1, 8]),
            ("RandomUniform", [], {"shape": [1, 8]}, TensorProto.FLOAT, [1, 8]),
            ("RandomNormalLike", ["P"], {}, TensorProto.FLOAT, [1, 8]),
            ("RandomUniformLike", ["P"], {}, TensorProto.FLOAT, [1, 8]),
            ("Bernoulli", ["P"], {}, TensorProto.FLOAT, [1, 8]),
            ("Multinomial", ["P"], {"sample_size": 4}, TensorProto.INT32, [1, 4]),
        ]
        for op, inputs, attrs, dtype, shape in cases:
            with self.subTest(op=op):
                model = make_model(
                    "random-fold",
                    [helper.make_node(op, inputs, ["R"], **attrs), helper.make_node("Neg", ["R"], ["Y"])],
                    [],
                    [("Y", dtype, shape)],
                    {"P": probs} if inputs else {},
                    opset=15,
                )
                optimized = onnxslim.slim(model)
                self.assertIn(op, [node.op_type for node in optimized.graph.node])

    def test_constant_folding_keeps_training_dropout(self):
        """Even constant inputs need a fresh mask on each run."""
        shape = [1, 8]
        model = make_model(
            "dropout-fold",
            [
                helper.make_node("Dropout", ["X", "", "training"], ["D"]),
                helper.make_node("Neg", ["D"], ["Y"]),
            ],
            [],
            [("Y", TensorProto.FLOAT, shape)],
            {"X": np.ones(shape, dtype=np.float32), "training": np.array(True)},
        )
        optimized = onnxslim.slim(model)
        self.assertIn("Dropout", [node.op_type for node in optimized.graph.node])

    def test_constant_folding_keeps_random_noise_per_run(self):
        shape = [1, 8]
        model = make_model(
            "random-noise",
            [
                helper.make_node("RandomNormal", [], ["noise"], shape=shape),
                helper.make_node("Add", ["X", "noise"], ["Y"]),
            ],
            [("X", shape)],
            [("Y", TensorProto.FLOAT, shape)],
            {},
        )
        optimized = onnxslim.slim(model)
        session = ort.InferenceSession(optimized.SerializeToString(), providers=["CPUExecutionProvider"])
        feeds = {"X": np.zeros(shape, dtype=np.float32)}
        self.assertFalse(np.array_equal(session.run(None, feeds)[0], session.run(None, feeds)[0]))

    def test_constant_folding_keeps_loop_with_random_body(self):
        body = helper.make_graph(
            [
                helper.make_node("Identity", ["cond_in"], ["cond_out"]),
                helper.make_node("RandomNormal", [], ["noise"], shape=[1]),
                helper.make_node("Add", ["state_in", "noise"], ["state_out"]),
            ],
            "body",
            [
                helper.make_tensor_value_info("i", TensorProto.INT64, []),
                helper.make_tensor_value_info("cond_in", TensorProto.BOOL, []),
                helper.make_tensor_value_info("state_in", TensorProto.FLOAT, [1]),
            ],
            [
                helper.make_tensor_value_info("cond_out", TensorProto.BOOL, []),
                helper.make_tensor_value_info("state_out", TensorProto.FLOAT, [1]),
            ],
        )
        model = make_model(
            "random-loop",
            [
                helper.make_node("Loop", ["count", "cond", "init"], ["L"], body=body),
                helper.make_node("Neg", ["L"], ["Y"]),
            ],
            [],
            [("Y", TensorProto.FLOAT, [1])],
            {"count": np.array(3, dtype=np.int64), "cond": np.array(True), "init": np.zeros(1, dtype=np.float32)},
        )
        optimized = onnxslim.slim(model)
        self.assertIn("Loop", [node.op_type for node in optimized.graph.node])

    def test_constant_folding_keeps_if_with_nested_random_branch(self):
        output = [helper.make_tensor_value_info("R", TensorProto.FLOAT, [1])]
        noise = helper.make_node("RandomNormal", [], ["R"], shape=[1])
        inner = helper.make_graph([noise], "inner", [], output)
        nested = helper.make_node("If", ["cond"], ["R"], then_branch=inner, else_branch=inner)
        outer = helper.make_graph([nested], "outer", [], output)
        model = make_model(
            "random-nested-if",
            [
                helper.make_node("If", ["cond"], ["I"], then_branch=outer, else_branch=outer),
                helper.make_node("Neg", ["I"], ["Y"]),
            ],
            [],
            [("Y", TensorProto.FLOAT, [1])],
            {"cond": np.array(True)},
        )
        optimized = onnxslim.slim(model)
        # Other passes inline an If with a constant condition. The sampling node must survive.
        self.assertIn("RandomNormal", [node.op_type for node in optimized.graph.node])

    def test_constant_attributes_keep_their_output_type(self):
        """value_float(s) is float32 and value_ints is int64, also when the model does not store the type."""
        for attribute, value, attribute_type, op_type, input_shape, output_shape in (
            ("value_float", 0.5, onnx.AttributeProto.FLOAT, "Mul", ["N", 2], ["N", 2]),
            ("value_floats", [0.5, 2.0], onnx.AttributeProto.FLOATS, "Mul", ["N", 2], ["N", 2]),
            ("value_ints", [], onnx.AttributeProto.INTS, "Reshape", [1, 1], []),
        ):
            with self.subTest(attribute=attribute, value=value):
                constant = helper.make_node("Constant", [], ["C"])
                constant.attribute.append(helper.make_attribute(attribute, value, attr_type=attribute_type))
                model = make_model(
                    "constant-attribute-type",
                    [constant, helper.make_node(op_type, ["X", "C"], ["Y"])],
                    [("X", input_shape)],
                    [("Y", TensorProto.FLOAT, output_shape)],
                    {},
                )
                feed_shape = [3 if dim == "N" else dim for dim in input_shape]
                feeds = {"X": np.arange(np.prod(feed_shape), dtype=np.float32).reshape(feed_shape)}
                optimized = self.assert_slim_preserves(model, feeds)
                self.assertNotIn("Constant", [node.op_type for node in optimized.graph.node])

    def test_if_branch_keeps_noop_that_forwards_an_outer_tensor(self):
        """ONNX requires a branch output to be produced in the branch, so its only node can not be erased."""
        noops = {
            "Reshape": helper.make_node("Reshape", ["H", "shape"], ["E"]),
            "Cast": helper.make_node("Cast", ["H"], ["E"], to=TensorProto.FLOAT),
            "Mul": helper.make_node("Mul", ["one", "H"], ["E"]),
            "Slice": helper.make_node("Slice", ["H", "start", "end", "start"], ["E"]),
            "Concat": helper.make_node("Concat", ["H"], ["E"], axis=0),
        }
        for op, noop in noops.items():
            with self.subTest(op=op):
                then_branch = helper.make_graph(
                    [helper.make_node("Neg", ["H"], ["T"])],
                    "then",
                    [],
                    [helper.make_tensor_value_info("T", TensorProto.FLOAT, [2, 3])],
                )
                else_branch = helper.make_graph(
                    [noop], "else", [], [helper.make_tensor_value_info("E", TensorProto.FLOAT, [2, 3])]
                )
                model = make_model(
                    "if-noop-branch",
                    [
                        helper.make_node("Abs", ["X"], ["H"]),
                        helper.make_node("ReduceMax", ["X"], ["M"], keepdims=0),
                        helper.make_node("Greater", ["M", "zero"], ["cond"]),
                        helper.make_node("If", ["cond"], ["Y"], then_branch=then_branch, else_branch=else_branch),
                    ],
                    [("X", [2, 3])],
                    [("Y", TensorProto.FLOAT, [2, 3])],
                    {
                        "shape": np.array([2, 3], dtype=np.int64),
                        "one": np.array(1, dtype=np.float32),
                        "zero": np.array(0, dtype=np.float32),
                        "start": np.array([0], dtype=np.int64),
                        "end": np.array([2], dtype=np.int64),
                    },
                )
                data = np.arange(1, 7, dtype=np.float32).reshape(2, 3)
                self.assert_slim_preserves(model, {"X": -data})
                self.assert_slim_preserves(model, {"X": data})

    def constant_if_model(self, condition, nodes, outputs, initializers=()):
        """A model whose If always takes the branch with the given nodes, outputs and initializers."""

        def branch(name, nodes, outputs, initializers=()):
            infos = [helper.make_tensor_value_info(output, TensorProto.FLOAT, None) for output in outputs]
            return helper.make_graph(nodes, name, [], infos, list(initializers))

        other_outputs = [f"O{i}" for i in range(len(outputs))]
        other = branch("other", [helper.make_node("Neg", ["X"], [output]) for output in other_outputs], other_outputs)
        taken = branch("taken", nodes, outputs, initializers)
        then_branch, else_branch = (taken, other) if condition else (other, taken)
        results = [f"Y{i}" for i in range(len(outputs))]
        return make_model(
            "constant-if",
            [helper.make_node("If", ["cond"], results, then_branch=then_branch, else_branch=else_branch)]
            + [helper.make_node("Mul", ["X", result], [f"{result}_out"]) for result in results],
            [("X", [2, 2])],
            [(f"{result}_out", TensorProto.FLOAT, [2, 2]) for result in results],
            {"cond": np.array(condition)},
        )

    def assert_inlined_if_preserves(self, nodes, outputs, initializers=()):
        for condition in (True, False):
            with self.subTest(condition=condition):
                model = self.constant_if_model(condition, nodes, outputs, initializers)
                optimized = self.assert_slim_preserves(model, {"X": np.array([[1, -2], [-3, 4]], dtype=np.float32)})
                self.assertNotIn("If", [node.op_type for node in optimized.graph.node])

    def test_inlined_if_keeps_branch_output_read_in_branch(self):
        """Nodes of the branch keep reading a branch output after it takes the name of the If output."""
        self.assert_inlined_if_preserves(
            [helper.make_node("Relu", ["X"], ["A"]), helper.make_node("Neg", ["A"], ["B"])],
            ["A", "B"],
        )

    def test_inlined_if_keeps_initializer_output(self):
        """A branch output that is an initializer has no node to take over the If output."""
        weight = numpy_helper.from_array(np.array([[1, 2], [3, 4]], dtype=np.float32), "W")
        self.assert_inlined_if_preserves([], ["W"], [weight])
        # The initializer can also be read in the branch.
        self.assert_inlined_if_preserves([helper.make_node("Add", ["W", "X"], ["B"])], ["W", "B"], [weight])

    def test_inlined_if_keeps_repeated_branch_output(self):
        """A branch can return the same tensor more than once."""
        feeds = {"X": np.array([[1, -2], [-3, 4]], dtype=np.float32)}
        nodes = [helper.make_node("Relu", ["X"], ["A"]), helper.make_node("Neg", ["A"], ["B"])]
        for condition in (True, False):
            with self.subTest(condition=condition):
                model = self.constant_if_model(condition, nodes, ["A", "B", "A", "A"])
                # ONNX Runtime can't run the original model.
                expected = ReferenceEvaluator(model).run(None, feeds)
                optimized = onnxslim.slim(model)
                onnx.checker.check_model(optimized, full_check=True)
                self.assertNotIn("If", [node.op_type for node in optimized.graph.node])
                session = ort.InferenceSession(optimized.SerializeToString(), providers=["CPUExecutionProvider"])
                np.testing.assert_allclose(expected, session.run(None, feeds))

    def test_weight_tying_keeps_constants_with_reused_names(self):
        """Two branches can use the same names for different tensors."""

        def branch(output, nodes, **initializers):
            return helper.make_graph(
                nodes,
                output,
                [],
                [helper.make_tensor_value_info(output, TensorProto.FLOAT, [2])],
                [helper.make_tensor(key, TensorProto.FLOAT, [2], value) for key, value in initializers.items()],
            )

        def scale_and_shift(output, scale, offset):
            nodes = [
                helper.make_node("Mul", ["X", "scale"], ["scaled"]),
                helper.make_node("Add", ["scaled", "offset"], [output]),
            ]
            return branch(output, nodes, scale=scale, offset=offset)

        computed = [helper.make_node("Mul", ["X", "W"], ["T"]), helper.make_node("Neg", ["T"], ["A"])]
        constant = [helper.make_node("Mul", ["X", "T"], ["B"])]
        cases = {
            "constants": (scale_and_shift("A", [1, 2], [3, 3]), scale_and_shift("B", [3, 3], [5, 1])),
            "constant and node output": (branch("A", computed, W=[2, 3]), branch("B", constant, T=[2, 3])),
        }
        for name, branches in cases.items():
            for then_branch, else_branch in (branches, branches[::-1]):
                with self.subTest(name=name, then_branch=then_branch.name):
                    model = make_model(
                        "reused-names",
                        [
                            helper.make_node("ReduceSum", ["X"], ["sum"], keepdims=0),
                            helper.make_node("Greater", ["sum", "zero"], ["cond"]),
                            helper.make_node("If", ["cond"], ["Y"], then_branch=then_branch, else_branch=else_branch),
                        ],
                        [("X", [2])],
                        [("Y", TensorProto.FLOAT, [2])],
                        {"zero": np.array(0, dtype=np.float32)},
                    )
                    self.assert_slim_preserves(model, {"X": np.array([1, 2], dtype=np.float32)})
                    self.assert_slim_preserves(model, {"X": np.array([-1, -2], dtype=np.float32)})

    def test_weight_tying_keeps_loop_constants_with_reused_names(self):
        """Two Loop bodies can use the same names for different tensors."""

        def body(name, scale, offset):
            return helper.make_graph(
                [
                    helper.make_node("Identity", ["cond_in"], ["cond_out"]),
                    helper.make_node("Mul", ["state_in", "scale"], ["scaled"]),
                    helper.make_node("Add", ["scaled", "offset"], ["state_out"]),
                ],
                name,
                [
                    helper.make_tensor_value_info("iteration", TensorProto.INT64, []),
                    helper.make_tensor_value_info("cond_in", TensorProto.BOOL, []),
                    helper.make_tensor_value_info("state_in", TensorProto.FLOAT, [2]),
                ],
                [
                    helper.make_tensor_value_info("cond_out", TensorProto.BOOL, []),
                    helper.make_tensor_value_info("state_out", TensorProto.FLOAT, [2]),
                ],
                [
                    helper.make_tensor("scale", TensorProto.FLOAT, [2], scale),
                    helper.make_tensor("offset", TensorProto.FLOAT, [2], offset),
                ],
            )

        model = make_model(
            "reused-names-in-loops",
            [
                helper.make_node("Loop", ["trips", "", "X"], ["A"], body=body("first", [1, 2], [3, 3])),
                helper.make_node("Loop", ["trips", "", "X"], ["B"], body=body("second", [3, 3], [5, 1])),
            ],
            [("X", [2])],
            [("A", TensorProto.FLOAT, [2]), ("B", TensorProto.FLOAT, [2])],
            {"trips": np.array(2, dtype=np.int64)},
        )
        self.assert_slim_preserves(model, {"X": np.array([1, 2], dtype=np.float32)})

    def test_subexpression_elimination_keeps_independent_random_draws(self):
        # Two RandomNormalLike nodes on the same input are two independent samples.
        shape = [1, 8]
        model = make_model(
            "random-draws",
            [
                helper.make_node("RandomNormalLike", ["X"], ["A"]),
                helper.make_node("RandomNormalLike", ["X"], ["B"]),
                helper.make_node("Sub", ["A", "B"], ["Y"]),
            ],
            [("X", shape)],
            [("Y", TensorProto.FLOAT, shape)],
            {},
        )
        optimized = onnxslim.slim(model)
        self.assertEqual([node.op_type for node in optimized.graph.node].count("RandomNormalLike"), 2)

    def test_subexpression_elimination_keeps_independent_dropout_masks(self):
        """Two unseeded Dropouts on the same input must sample independently."""
        shape = [1, 8]
        model = make_model(
            "dropout-draws",
            [
                helper.make_node("Dropout", ["X", "", "training"], ["A"]),
                helper.make_node("Dropout", ["X", "", "training"], ["B"]),
                helper.make_node("Sub", ["A", "B"], ["Y"]),
            ],
            [("X", shape)],
            [("Y", TensorProto.FLOAT, shape)],
            {"training": np.array(True)},
        )
        optimized = onnxslim.slim(model)
        self.assertEqual([node.op_type for node in optimized.graph.node].count("Dropout"), 2)

    def test_subexpression_elimination_merges_seeded_random_draws(self):
        # With the same explicit seed both nodes produce the same stream.
        shape = [1, 8]
        model = make_model(
            "seeded-random-draws",
            [
                helper.make_node("RandomNormalLike", ["X"], ["A"], seed=1.0),
                helper.make_node("RandomNormalLike", ["X"], ["B"], seed=1.0),
                helper.make_node("Sub", ["A", "B"], ["Y"]),
            ],
            [("X", shape)],
            [("Y", TensorProto.FLOAT, shape)],
            {},
        )
        optimized = onnxslim.slim(model)
        self.assertEqual([node.op_type for node in optimized.graph.node].count("RandomNormalLike"), 1)


@pytest.mark.parametrize(
    ("argument", "name", "dtype"),
    [
        ("t:0", "t:0", TensorProto.FLOAT),
        ("t:0:fp32", "t:0", TensorProto.FLOAT),
        ("t:0:fp16", "t:0", TensorProto.FLOAT16),
        ("t:fp16", "t:fp16", TensorProto.FLOAT),
        ("t:fp16:int32", "t:fp16", TensorProto.INT32),
    ],
)
@pytest.mark.parametrize("kwarg", ["inputs", "outputs"])
def test_modification_of_tensor_name_with_colon(kwarg, argument, name, dtype):
    """A tensor name containing ':' works with and without a dtype, and an exact name takes precedence."""
    names = ["t", "t:0", "t:fp16"]
    x = [helper.make_tensor_value_info(n if kwarg == "inputs" else f"x_{n}", TensorProto.FLOAT, [1, 3]) for n in names]
    y = [helper.make_tensor_value_info(n if kwarg == "outputs" else f"y_{n}", TensorProto.FLOAT, [1, 3]) for n in names]
    nodes = [helper.make_node("Neg", [i.name], [o.name]) for i, o in zip(x, y)]
    model = helper.make_model(helper.make_graph(nodes, "g", x, y), opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    others = [n for n in names if n != name]

    slimmed = onnxslim.slim(model, no_shape_infer=True, **{kwarg: [argument, *others]})

    values = {value.name: value.type.tensor_type.elem_type for value in getattr(slimmed.graph, kwarg[:-1])}
    assert values == {name: dtype, **dict.fromkeys(others, TensorProto.FLOAT)}


if __name__ == "__main__":
    unittest.main()
