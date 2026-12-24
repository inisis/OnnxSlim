import copy

import numpy as np
import onnx
import pytest
import sympy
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


@pytest.mark.parametrize("ceil_mode", [0, 1])
def test_lp_pool_preserves_symbolic_spatial_formula(ceil_mode):
    model = unary_model(
        "LpPool", ["N", 3, "H", "W"], kernel_shape=[2, 2], strides=[2, 2], ceil_mode=ceil_mode
    )
    height, width = ("ceiling(H/2)", "ceiling(W/2)") if ceil_mode else ("(H//2)", "(W//2)")

    shape = output_shape(model)

    assert shape[:2] == ["N", 3]
    assert shape[2:] == [height, width]


def test_lp_pool_matches_onnx_for_concrete_shapes():
    model = unary_model(
        "LpPool", [1, 3, 9, 11], kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1]
    )

    assert output_shape(model) == onnx_output_shape(model)


@pytest.mark.parametrize(
    "op_type, attrs, width, expected",
    [
        ("LpPool", {"kernel_shape": [3], "strides": [2], "auto_pad": "SAME_UPPER"}, 9, 5),
        ("LpPool", {"kernel_shape": [3], "strides": [2], "auto_pad": "SAME_LOWER"}, 9, 5),
        ("MaxPool", {"kernel_shape": [3], "strides": [2], "auto_pad": "SAME_UPPER"}, 9, 5),
        ("AveragePool", {"kernel_shape": [3], "strides": [2], "auto_pad": "SAME_LOWER"}, 9, 5),
        ("LpPool", {"kernel_shape": [2], "strides": [2], "pads": [0, 1], "ceil_mode": 1}, 8, 4),
        ("MaxPool", {"kernel_shape": [2], "strides": [2], "pads": [0, 1], "ceil_mode": 1}, 8, 4),
        ("AveragePool", {"kernel_shape": [2], "strides": [2], "pads": [0, 1], "ceil_mode": 1}, 8, 4),
        ("MaxPool", {"kernel_shape": [2], "strides": [2], "dilations": [2], "auto_pad": "SAME_UPPER"}, 9, 4),
        (
            "MaxPool",
            {"kernel_shape": [3], "strides": [4], "dilations": [3], "auto_pad": "SAME_UPPER", "ceil_mode": 1},
            12,
            2,
        ),
        ("MaxPool", {"kernel_shape": [2], "strides": [2], "dilations": [2], "auto_pad": "SAME_UPPER"}, 2, 1),
    ],
)
def test_symbolic_pool_shape_matches_onnxruntime(op_type, attrs, width, expected):
    ort = pytest.importorskip("onnxruntime")
    model = unary_model(op_type, ["N", 3, "W"], **attrs)
    model.graph.output[0].type.tensor_type.elem_type = TensorProto.FLOAT
    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    real = session.run(None, {"input": np.zeros((1, 3, width), np.float32)})[0].shape[2]

    dim = sympy.sympify(output_shape(model)[2], locals={"W": sympy.Symbol("W")})

    assert real == expected
    assert dim.subs("W", width) == expected
