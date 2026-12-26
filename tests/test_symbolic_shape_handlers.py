import copy

import numpy as np
import onnx
import onnxslim
from onnx import helper, numpy_helper, TensorProto
from onnxslim.core import shape_infer


def value_info_shape(value_info):
    return [
        dim.dim_value if dim.HasField("dim_value") else dim.dim_param
        for dim in value_info.type.tensor_type.shape.dim
    ]


def output_shape(model):
    inferred = shape_infer(model)
    onnx.checker.check_model(inferred)
    return value_info_shape(inferred.graph.output[0])


def onnx_output_shape(model):
    return value_info_shape(
        onnx.shape_inference.infer_shapes(copy.deepcopy(model)).graph.output[0]
    )


def unary_model(op_type, input_shape, **attrs):
    graph = helper.make_graph(
        [helper.make_node(op_type, ["input"], ["output"], **attrs)],
        op_type,
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, input_shape)],
        [helper.make_tensor_value_info("output", TensorProto.UNDEFINED, None)],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])


def test_flatten_preserves_symbolic_products():
    model = unary_model("Flatten", ["N", 3, "H", 5], axis=2)

    assert output_shape(model) == ["3*N", "5*H"]


def test_space_depth_preserves_symbolic_relations():
    space_to_depth = unary_model("SpaceToDepth", ["N", "C", "H", "W"], blocksize=2)
    depth_to_space = unary_model("DepthToSpace", ["N", "C", "H", "W"], blocksize=2)

    assert output_shape(space_to_depth) == ["N", "4*C", "floor(H/2)", "floor(W/2)"]
    assert output_shape(depth_to_space) == ["N", "floor(C/4)", "2*H", "2*W"]


def conv_transpose_model(weight_shape=(3, 4, 3, 3), input_shape=None, **attrs):
    weights = numpy_helper.from_array(
        np.zeros(weight_shape, dtype=np.float32), name="weights"
    )
    input_shape = input_shape or ["N", weight_shape[0], "H", "W"]
    graph = helper.make_graph(
        [helper.make_node("ConvTranspose", ["input", "weights"], ["output"], **attrs)],
        "ConvTranspose",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, input_shape)],
        [helper.make_tensor_value_info("output", TensorProto.UNDEFINED, None)],
        [weights],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])


def test_conv_transpose_preserves_symbolic_spatial_formula():
    explicit_pads = conv_transpose_model(strides=[2, 2], pads=[1, 1, 1, 1])
    same_padding = conv_transpose_model(
        weight_shape=(4, 3, 3, 3), group=2, strides=[2, 2], auto_pad="SAME_UPPER"
    )
    explicit_shape = conv_transpose_model(output_shape=[11, 13])

    assert output_shape(explicit_pads) == ["N", 4, "2*H - 1", "2*W - 1"]
    assert output_shape(same_padding) == ["N", 6, "2*H", "2*W"]
    assert output_shape(explicit_shape) == ["N", 4, 11, 13]


def test_handlers_match_onnx_for_concrete_shapes():
    models = [
        unary_model("Flatten", [2, 3, 4, 5], axis=0),
        unary_model("Flatten", [2, 3, 4, 5], axis=-1),
        unary_model("SpaceToDepth", [2, 3, 8, 10], blocksize=2),
        unary_model("DepthToSpace", [2, 12, 4, 5], blocksize=2),
        conv_transpose_model(
            weight_shape=(2, 3, 3),
            input_shape=[1, 2, 5],
            strides=[2],
            pads=[1, 1],
        ),
        conv_transpose_model(
            weight_shape=(2, 3, 3, 3, 3),
            input_shape=[1, 2, 4, 5, 6],
            strides=[2, 1, 2],
            pads=[1, 1, 1, 1, 1, 1],
        ),
    ]

    for model in models:
        assert output_shape(model) == onnx_output_shape(model)


def test_reduce_sum_with_empty_axes():
    input_shape = ["N", 3, "H"]
    for attrs, expected in (
        ({}, [1, 1, 1]),
        ({"keepdims": 0}, []),
        ({"noop_with_empty_axes": 1}, input_shape),
    ):
        graph = helper.make_graph(
            [helper.make_node("ReduceSum", ["input", "axes"], ["output"], **attrs)],
            "ReduceSum",
            [helper.make_tensor_value_info("input", TensorProto.FLOAT, input_shape)],
            [helper.make_tensor_value_info("output", TensorProto.UNDEFINED, None)],
            [numpy_helper.from_array(np.array([], dtype=np.int64), "axes")],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
        assert output_shape(model) == expected


def test_reshape_allowzero_preserves_literal_zeros():
    for attrs, target, expected in (
        ({}, [0, 0], ["N", 0]),
        ({"allowzero": 0}, [0, 0], ["N", 0]),
        ({"allowzero": 1}, [0, 0], [0, 0]),
        ({"allowzero": 1}, [0, 6], [0, 6]),
    ):
        graph = helper.make_graph(
            [helper.make_node("Reshape", ["input", "shape"], ["output"], **attrs)],
            "Reshape",
            [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["N", 0, 3])],
            [helper.make_tensor_value_info("output", TensorProto.UNDEFINED, None)],
            [numpy_helper.from_array(np.array(target, dtype=np.int64), "shape")],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)])
        assert onnx_output_shape(model) == expected
        assert output_shape(model) == expected


def test_resize_with_axes_keeps_other_dimensions():
    import onnxruntime as ort

    for attrs, name, values, expected in (
        ({"axes": [2, 3]}, "sizes", np.array([16, 5], dtype=np.int64), ["N", 3, 16, 5]),
        ({"axes": [-1, 2]}, "sizes", np.array([5, 16], dtype=np.int64), ["N", 3, 16, 5]),
        ({"axes": [3, 2]}, "scales", np.array([2.0, 0.5], dtype=np.float32), ["N", 3, 4, 20]),
        (
            {"axes": [2, 3], "keep_aspect_ratio_policy": "not_larger"},
            "sizes",
            np.array([16, 5], dtype=np.int64),
            ["N", 3, 4, 5],
        ),
        (
            {"axes": [2, 3], "keep_aspect_ratio_policy": "not_smaller"},
            "sizes",
            np.array([16, 5], dtype=np.int64),
            ["N", 3, 16, 20],
        ),
    ):
        inputs = ["input", "", "scales"] if name == "scales" else ["input", "", "", "sizes"]
        graph = helper.make_graph(
            [helper.make_node("Resize", inputs, ["output"], **attrs)],
            "Resize",
            [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["N", 3, 8, 10])],
            [helper.make_tensor_value_info("output", TensorProto.FLOAT, None)],
            [numpy_helper.from_array(values, name)],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10)
        sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
        (actual,) = sess.run(None, {"input": np.zeros((2, 3, 8, 10), dtype=np.float32)})
        assert list(actual.shape) == [2, *expected[1:]]
        assert output_shape(model) == expected


def resize_model(input_shape, resize_inputs, nodes=(), initializers=(), sizes_shape=None, **attrs):
    graph = helper.make_graph(
        [
            *nodes,
            helper.make_node("Resize", ["input", "", *resize_inputs], ["output"], **attrs),
            helper.make_node("Shape", ["output"], ["output_shape"]),
        ],
        "Resize",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, input_shape)]
        + ([] if sizes_shape is None else [helper.make_tensor_value_info("sizes", TensorProto.INT64, sizes_shape)]),
        [
            helper.make_tensor_value_info("output", TensorProto.FLOAT, None),
            helper.make_tensor_value_info("output_shape", TensorProto.INT64, [len(input_shape)]),
        ],
        [numpy_helper.from_array(value, name) for name, value in initializers],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10)


def test_resize_with_empty_scales_and_runtime_sizes():
    import onnxruntime as ort

    empty_scales = [("scales", np.array([], dtype=np.float32))]
    for attrs, sizes, kept in (
        ({}, [2, 3, 16, 5], []),
        ({"axes": [2, 3]}, [16, 5], [2, 3]),
        ({"axes": [2, 3], "keep_aspect_ratio_policy": "not_larger"}, [16, 5], [2, 3]),
    ):
        model = resize_model([2, 3, 8, 10], ["scales", "sizes"], (), empty_scales, [len(sizes)], **attrs)
        shape = output_shape(model)
        assert len(shape) == 4
        # Dimensions that Resize does not touch are kept, the others are unknown.
        assert shape[: len(kept)] == kept
        assert all(isinstance(dim, str) for dim in shape[len(kept) :])

        feeds = {"input": np.zeros((2, 3, 8, 10), dtype=np.float32), "sizes": np.array(sizes, dtype=np.int64)}
        results = [
            ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, feeds)
            for m in (model, onnxslim.slim(copy.deepcopy(model)))
        ]
        for expected, actual in zip(*results):
            np.testing.assert_array_equal(actual, expected)


def test_resize_with_symbolic_sizes():
    nodes = [
        helper.make_node("Shape", ["input"], ["input_shape"]),
        helper.make_node("Mul", ["input_shape", "factors"], ["sizes"]),
    ]
    factors = [("factors", np.array([1, 1, 2, 3], dtype=np.int64))]
    model = resize_model(["N", 3, "H", 10], ["", "sizes"], nodes, factors)

    assert output_shape(model) == ["N", 3, "2*H", 30]


def test_resize_with_runtime_scales_keeps_other_dimensions():
    model = resize_model(["N", 3, 8, 10], ["scales"], axes=[2, 3])
    model.graph.input.append(helper.make_tensor_value_info("scales", TensorProto.FLOAT, [2]))

    shape = output_shape(model)
    assert shape[:2] == ["N", 3]
    assert all(isinstance(dim, str) for dim in shape[2:])


def test_split_num_outputs_keeps_smaller_last_chunk():
    import onnxruntime as ort

    for axis_length, expected_sizes in [(5, [2, 2, 1]), (6, [2, 2, 2])]:
        names = ["a", "b", "c"]
        graph = helper.make_graph(
            [helper.make_node("Split", ["input"], names, axis=-1, num_outputs=3)],
            "split_with_num_outputs",
            [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["N", axis_length])],
            [helper.make_tensor_value_info(name, TensorProto.FLOAT, [None, None]) for name in names],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10)
        onnx.checker.check_model(model, full_check=True)
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        sess = ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])
        data = np.arange(2 * axis_length, dtype=np.float32).reshape(2, axis_length)
        expected = sess.run(None, {"input": data})
        assert [out.shape[1] for out in expected] == expected_sizes

        inferred = shape_infer(model)
        assert [value_info_shape(out) for out in inferred.graph.output] == [
            ["N", size] for size in expected_sizes
        ]
        onnx.checker.check_model(inferred, full_check=True)
        inferred_sess = ort.InferenceSession(
            inferred.SerializeToString(), options, providers=["CPUExecutionProvider"]
        )
        for output, expected_output in zip(inferred_sess.run(None, {"input": data}), expected):
            np.testing.assert_array_equal(output, expected_output)
