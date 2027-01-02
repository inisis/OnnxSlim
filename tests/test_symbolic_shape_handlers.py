import copy

import numpy as np
import onnx
import onnxslim
import pytest
import sympy
from onnx import helper, numpy_helper, TensorProto
from onnxslim.core import shape_infer
from packaging import version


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


@pytest.mark.parametrize("op_type,a,b", [("Max", 2, 3), ("Min", 5, 4)])
@pytest.mark.parametrize("inputs", [["a", "b", "shape"], ["shape", "a", "b"], ["shape"]])
def test_symbolic_extrema_use_all_inputs(op_type: str, a: int, b: int, inputs: list) -> None:
    graph = helper.make_graph(
        [
            helper.make_node("Shape", ["input"], ["shape"]),
            helper.make_node(op_type, inputs, ["bound"]),
            helper.make_node("ConstantOfShape", ["bound"], ["output"]),
        ],
        op_type,
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["N"])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [None])],
        [
            helper.make_tensor(name, TensorProto.INT64, [1], [value])
            for name, value in (("a", a), ("b", b))
            if name in inputs
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])

    assert output_shape(model) == ["N" if len(inputs) == 1 else f"{op_type}({b}, N)"]


@pytest.mark.parametrize("op_type,sign", [("Min", 1), ("Max", -1)])
@pytest.mark.parametrize("inputs", [["b", "a", "c"], ["a", "b", "c"], ["a", "c", "b"]])
def test_symbolic_extrema_all_unbounded_inputs(op_type, sign, inputs):
    k = 2**31
    # Mirror the subtraction for Max so both output dimensions are positive.
    diff = ["bound", "offset"] if op_type == "Min" else ["offset", "bound"]
    graph = helper.make_graph(
        [
            helper.make_node(op_type, inputs, ["bound"]),
            helper.make_node("Sub", diff, ["shape"]),
            helper.make_node("ConstantOfShape", ["shape"], ["output"]),
        ],
        op_type,
        [],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [None])],
        [
            helper.make_tensor(name, TensorProto.INT64, [1], [sign * (k + delta)])
            for name, delta in (("a", 3), ("b", 2), ("c", 5), ("offset", 0))
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])

    assert output_shape(model) == [2]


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


def test_reduce_sum_with_omitted_axes_placeholder():
    input_shape = ["N", 3, "H", 5]
    for attrs, expected in (
        ({"keepdims": 0}, []),
        ({}, [1, 1, 1, 1]),
        ({"noop_with_empty_axes": 1}, input_shape),
    ):
        graph = helper.make_graph(
            [
                helper.make_node("Flatten", ["X"], ["Z"], axis=2),
                helper.make_node("ReduceSum", ["X", ""], ["Y"], **attrs),
            ],
            "ReduceSum",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, input_shape)],
            [
                helper.make_tensor_value_info("Y", TensorProto.FLOAT, [None] * len(expected)),
                helper.make_tensor_value_info("Z", TensorProto.FLOAT, [None, None]),
            ],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
        onnx.checker.check_model(model, full_check=True)
        inferred = shape_infer(model)
        # Falling back to ONNX for the whole graph loses Flatten's symbolic products.
        assert [value_info_shape(out) for out in inferred.graph.output] == [expected, ["3*N", "5*H"]]


@pytest.mark.parametrize(
    "length,attrs,expected",
    [
        (1, {"keepdims": 0}, None),
        (1, {"keepdims": 1}, None),
        (0, {"keepdims": 0}, []),
        (0, {}, [1, 1, 1]),
        (0, {"noop_with_empty_axes": 1, "keepdims": 0}, ["N", 3, "H"]),
    ],
)
def test_reduce_sum_with_runtime_axes(length, attrs, expected):
    graph = helper.make_graph(
        [
            helper.make_node("Flatten", ["X"], ["Z"], axis=2),
            helper.make_node("ReduceSum", ["X", "axes"], ["Y"], **attrs),
            helper.make_node("Shape", ["Y"], ["S"]),
        ],
        "ReduceSum",
        [
            helper.make_tensor_value_info("X", TensorProto.FLOAT, ["N", 3, "H"]),
            helper.make_tensor_value_info("axes", TensorProto.INT64, [length]),
        ],
        [
            helper.make_tensor_value_info("S", TensorProto.INT64, [None]),
            helper.make_tensor_value_info("Z", TensorProto.FLOAT, [None, None]),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    onnx.checker.check_model(model, full_check=True)
    inferred = shape_infer(model)
    onnx.checker.check_model(inferred, full_check=True)
    # No rank is declared for the intermediate result.
    reduced = next(vi for vi in inferred.graph.value_info if vi.name == "Y")
    assert reduced.type.tensor_type.HasField("shape")
    dims = value_info_shape(reduced)
    if expected is None:
        assert len(dims) == (3 if attrs["keepdims"] else 2)
        assert all(isinstance(d, str) and d for d in dims)
        assert len(set(dims)) == len(dims)
        assert set(dims).isdisjoint({"N", "H"})
    else:
        assert dims == expected
    assert [value_info_shape(out) for out in inferred.graph.output] == [[len(dims)], ["3*N", "H"]]


def test_reduce_sum_with_multiple_runtime_axes_falls_back_to_onnx():
    # The axes length alone doesn't tell us which dimension survives.
    graph = helper.make_graph(
        [helper.make_node("ReduceSum", ["X", "axes"], ["Y"], keepdims=0)],
        "ReduceSum",
        [
            helper.make_tensor_value_info("X", TensorProto.FLOAT, ["N", 3, "H"]),
            helper.make_tensor_value_info("axes", TensorProto.INT64, [2]),
        ],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, ["R"])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    onnx.checker.check_model(model, full_check=True)
    assert output_shape(model) == onnx_output_shape(model) == ["R"]


REDUCTIONS = (
    "ReduceMean",
    "ReduceMin",
    "ReduceMax",
    "ReduceL1",
    "ReduceL2",
    "ReduceLogSum",
    "ReduceLogSumExp",
    "ReduceSumSquare",
)


def reduction_graph(op, *, axes, shape, keepdims, noop=0, opset=18, mode="initializer"):
    """Keep the reduction intermediate unannotated and exercise its consumers."""
    inputs = [helper.make_tensor_value_info("X", TensorProto.FLOAT, shape)]
    names = ["X"]
    attrs = {"keepdims": keepdims}
    constants = []
    nodes = []
    if opset < 18:
        if axes is not None:
            attrs["axes"] = axes
    else:
        attrs["noop_with_empty_axes"] = noop
        if mode == "omitted":
            names.append("")
        elif mode == "runtime":
            names.append("axes")
            inputs.append(helper.make_tensor_value_info("axes", TensorProto.INT64, [axes]))
        elif axes is not None:
            names.append("axes")
            tensor = numpy_helper.from_array(np.asarray(axes, dtype=np.int64), name="axes")
            if mode == "constant":
                nodes.append(helper.make_node("Constant", [], ["axes"], value=tensor))
            else:
                constants.append(tensor)
    nodes.extend(
        [
            helper.make_node(op, names, ["Y"], **attrs),
            helper.make_node("Shape", ["Y"], ["S"]),
        ]
    )
    graph = helper.make_graph(
        nodes, op, inputs,
        [helper.make_tensor_value_info("S", TensorProto.INT64, [None])],
        initializer=constants,
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])


def infer_reduction(model):
    from onnxslim.core.shape_inference import ShapeInferencer

    onnx.checker.check_model(model, full_check=True)
    inferred = ShapeInferencer.infer_shapes(model)
    onnx.checker.check_model(inferred, full_check=True)
    vi = next(v for v in inferred.graph.value_info if v.name == "Y")
    assert vi.type.tensor_type.elem_type == TensorProto.FLOAT
    assert vi.type.tensor_type.HasField("shape")
    shape = value_info_shape(vi)
    assert value_info_shape(inferred.graph.output[0]) == [len(shape)]
    return shape


@pytest.mark.parametrize("op", REDUCTIONS)
@pytest.mark.parametrize(
    "mode,axes,keepdims,noop,expected",
    [
        ("initializer", [0, -1], 1, 0, [1, 3, "H", 1]),
        ("constant", [1, -1], 0, 0, ["N", "H"]),
        ("initializer", [], 0, 0, []),
        ("initializer", [], 0, 1, ["N", 3, "H", 5]),
        ("omitted", None, 1, 0, [1, 1, 1, 1]),
        ("omitted", None, 0, 1, ["N", 3, "H", 5]),
        ("initializer", None, 0, 0, []),
        ("runtime", 0, 1, 0, [1, 1, 1, 1]),
        ("runtime", 0, 0, 1, ["N", 3, "H", 5]),
    ],
)
def test_reduction_known_axes(op, mode, axes, keepdims, noop, expected):
    model = reduction_graph(
        op, axes=axes, shape=["N", 3, "H", 5], keepdims=keepdims, noop=noop, mode=mode
    )
    assert infer_reduction(model) == expected


@pytest.mark.parametrize("op", REDUCTIONS)
@pytest.mark.parametrize("keepdims,length", [(1, 1), (0, 1), (1, "K")])
def test_reduction_runtime_axes(op, keepdims, length):
    model = reduction_graph(
        op, axes=length, shape=["B", 1, "T", 32], keepdims=keepdims, mode="runtime"
    )
    shape = infer_reduction(model)
    if keepdims:
        # Regardless of the chosen axis a singleton stays a singleton.
        assert len(shape) == 4 and shape[1] == 1
        del shape[1]
    assert len(shape) == 3
    assert all(isinstance(dim, str) and dim for dim in shape)
    assert len(set(shape)) == 3 and set(shape).isdisjoint({"B", "T", "K"})


@pytest.mark.parametrize("op", REDUCTIONS)
def test_reduction_legacy_axes_agree_with_native_onnx(op):
    model = reduction_graph(op, axes=[-1, 0], shape=["B", 3, "T", 4], keepdims=0, opset=13)
    native = onnx.shape_inference.infer_shapes(model)
    vi = next(v for v in native.graph.value_info if v.name == "Y")
    assert infer_reduction(model) == value_info_shape(vi) == [3, "T"]


@pytest.mark.parametrize("op", REDUCTIONS)
def test_reduction_of_scalar(op):
    model = reduction_graph(op, axes=None, shape=[], keepdims=1)
    assert infer_reduction(model) == []


def test_reduction_overridable_initializer_is_not_a_constant():
    model = reduction_graph(
        "ReduceMean", axes=1, shape=["B", "T", 16], keepdims=0, mode="runtime"
    )
    model.graph.initializer.append(numpy_helper.from_array(np.array([1], dtype=np.int64), name="axes"))
    dims = infer_reduction(model)
    assert len(dims) == 2
    assert all(isinstance(dim, str) and dim not in {"B", "T"} for dim in dims)


@pytest.mark.parametrize("op", REDUCTIONS)
def test_runtime_reduction_geometry_matches_ort(op):
    ort = pytest.importorskip("onnxruntime")
    model = reduction_graph(
        op, axes=1, shape=["B", 1, "T", 4], keepdims=1, mode="runtime"
    )
    model.ir_version = 8
    symbolic = infer_reduction(model)
    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    data = np.ones((2, 1, 3, 4), dtype=np.float32)
    for axis in (0, 1, -2, -1):
        feed = {"X": data, "axes": np.array([axis], dtype=np.int64)}
        actual = session.run(["S"], feed)[0].tolist()
        assert len(actual) == len(symbolic)
        assert all(d == size for d, size in zip(symbolic, actual) if isinstance(d, int))
        expected = list(data.shape)
        expected[axis] = 1
        assert actual == expected


def test_ambiguous_runtime_axes_do_not_erase_declared_output():
    graph = helper.make_graph(
        [helper.make_node("ReduceMean", ["X", "axes"], ["Y"], keepdims=0)],
        "dynamic",
        [
            helper.make_tensor_value_info("X", TensorProto.FLOAT, ["N", 3, "H"]),
            helper.make_tensor_value_info("axes", TensorProto.INT64, ["K"]),
        ],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, ["R"])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    assert output_shape(model) == ["R"]


def reduce_prod_model(inputs, output_shape, axes_input=None, axes_length=2, opset=18, **attrs):
    """Build a ReduceProd model whose Flatten branch only stays symbolic without a whole-graph fallback."""
    graph_inputs = [helper.make_tensor_value_info("X", TensorProto.FLOAT, ["N", 3, "H", 5])]
    initializers = []
    if axes_input is not None:
        initializers.append(numpy_helper.from_array(np.array(axes_input, dtype=np.int64), "axes"))
    elif "axes" in inputs:
        graph_inputs.append(helper.make_tensor_value_info("axes", TensorProto.INT64, [axes_length]))
    graph = helper.make_graph(
        [
            helper.make_node("Flatten", ["X"], ["Z"], axis=2),
            helper.make_node("ReduceProd", inputs, ["Y"], **attrs),
        ],
        "ReduceProd",
        graph_inputs,
        [
            helper.make_tensor_value_info("Y", TensorProto.FLOAT, output_shape),
            helper.make_tensor_value_info("Z", TensorProto.FLOAT, [None, None]),
        ],
        initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    if output_shape is not None:
        # The checker requires a shape on every graph output.
        onnx.checker.check_model(model, full_check=True)
    return model


@pytest.mark.parametrize(
    "axes,attrs,expected",
    [
        ([1], {}, ["N", 1, "H", 5]),
        ([1], {"keepdims": 0}, ["N", "H", 5]),
        ([-1, 0], {}, [1, 3, "H", 1]),
        ([-1, 0], {"keepdims": 0}, [3, "H"]),
        ([], {}, [1, 1, 1, 1]),
        ([], {"keepdims": 0}, []),
        ([], {"noop_with_empty_axes": 1}, ["N", 3, "H", 5]),
    ],
)
def test_reduce_prod_with_constant_axes_input(axes, attrs, expected):
    model = reduce_prod_model(["X", "axes"], [None] * len(expected), axes_input=axes, **attrs)

    inferred = shape_infer(model)
    assert [value_info_shape(out) for out in inferred.graph.output] == [expected, ["3*N", "5*H"]]


@pytest.mark.parametrize("inputs", [["X"], ["X", ""]])
@pytest.mark.parametrize(
    "attrs,expected",
    [
        ({}, [1, 1, 1, 1]),
        ({"keepdims": 0}, []),
        ({"noop_with_empty_axes": 1}, ["N", 3, "H", 5]),
    ],
)
def test_reduce_prod_with_omitted_axes(inputs, attrs, expected):
    model = reduce_prod_model(inputs, [None] * len(expected), **attrs)

    inferred = shape_infer(model)
    assert [value_info_shape(out) for out in inferred.graph.output] == [expected, ["3*N", "5*H"]]


@pytest.mark.parametrize(
    "axes_length,keepdims,rank", [(2, 1, 4), ("K", 1, 4), (0, 1, 4), (1, 0, 3), (2, 0, 2), (4, 0, 0)]
)
def test_reduce_prod_with_runtime_axes_infers_rank(axes_length, keepdims, rank):
    model = reduce_prod_model(["X", "axes"], None, axes_length=axes_length, keepdims=keepdims)

    inferred = shape_infer(model)
    onnx.checker.check_model(inferred, full_check=True)
    reduced, flattened = inferred.graph.output
    dims = value_info_shape(reduced)
    assert len(dims) == rank and all(isinstance(dim, str) and dim for dim in dims)
    assert len(set(dims)) == rank
    assert value_info_shape(flattened) == ["3*N", "5*H"]


@pytest.mark.parametrize("axes_length", [0, "K"])
def test_reduce_prod_with_runtime_axes_keeps_declared_shape(axes_length):
    # The output rank depends on the number of axes, so only the declared shape is known.
    declared = ["N", "H"] if axes_length else []
    model = reduce_prod_model(["X", "axes"], declared, axes_length=axes_length, keepdims=0)

    reduced, flattened = shape_infer(model).graph.output
    assert reduced.type.tensor_type.HasField("shape")
    assert value_info_shape(reduced) == declared
    assert value_info_shape(flattened) == ["3*N", "5*H"]


@pytest.mark.parametrize("keepdims,rank", [(1, 4), (0, 3)])
def test_reduce_prod_with_symbolic_axes_from_shape(keepdims, rank):
    # The axes value is tracked here, but as the symbol "A" instead of a number.
    graph = helper.make_graph(
        [
            helper.make_node("Flatten", ["X"], ["Z"], axis=2),
            helper.make_node("Shape", ["axis_selector"], ["axes"]),
            helper.make_node("ReduceProd", ["X", "axes"], ["Y"], keepdims=keepdims),
        ],
        "ReduceProd",
        [
            helper.make_tensor_value_info("X", TensorProto.FLOAT, ["N", 3, "H", 5]),
            helper.make_tensor_value_info("axis_selector", TensorProto.FLOAT, ["A"]),
        ],
        [
            helper.make_tensor_value_info("Y", TensorProto.FLOAT, [None] * rank),
            helper.make_tensor_value_info("Z", TensorProto.FLOAT, [None, None]),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    onnx.checker.check_model(model, full_check=True)

    reduced, flattened = (value_info_shape(out) for out in shape_infer(model).graph.output)
    assert len(reduced) == rank and all(isinstance(dim, str) and dim for dim in reduced)
    assert flattened == ["3*N", "5*H"]


@pytest.mark.parametrize(
    "attrs,expected",
    [
        ({"axes": [1, -1]}, ["N", 1, "H", 1]),
        ({"axes": [1, -1], "keepdims": 0}, ["N", "H"]),
        ({}, [1, 1, 1, 1]),
    ],
)
def test_reduce_prod_with_axes_attribute(attrs, expected):
    model = reduce_prod_model(["X"], [None] * len(expected), opset=13, **attrs)

    inferred = shape_infer(model)
    assert [value_info_shape(out) for out in inferred.graph.output] == [expected, ["3*N", "5*H"]]


@pytest.mark.parametrize("opset", [13, 18])
@pytest.mark.parametrize("keepdims", [0, 1])
@pytest.mark.parametrize("axes", [None, [-1]])
@pytest.mark.parametrize("consumer", ["ConstantOfShape", "Reshape"])
def test_reduce_prod_propagates_symbolic_dimension_product(opset, keepdims, axes, consumer):
    # Shape -> ReduceProd is how exporters compute the number of elements.
    attrs = {"keepdims": keepdims}
    inputs, initializers = ["shape"], []
    if axes is not None and opset < 18:
        attrs["axes"] = axes
    elif axes is not None:
        inputs.append("axes")
        initializers.append(numpy_helper.from_array(np.array(axes, dtype=np.int64), "axes"))
    nodes = [helper.make_node("Shape", ["X"], ["shape"]), helper.make_node("ReduceProd", inputs, ["size"], **attrs)]
    size = "size"
    if not keepdims:
        initializers.append(numpy_helper.from_array(np.array([0], dtype=np.int64), "zero"))
        nodes.append(helper.make_node("Unsqueeze", ["size", "zero"], ["size_1d"]))
        size = "size_1d"
    nodes.append(helper.make_node(consumer, ["X", size] if consumer == "Reshape" else [size], ["Y"]))
    graph = helper.make_graph(
        nodes,
        "ReduceProd",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, ["N", 3, "H"])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [None])],
        initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])

    assert output_shape(model) == ["3*H*N"]


def runtime_unsqueeze(axes_length, input_shape, declared=None, default=None):
    """Build an opset 13 Unsqueeze with a runtime axes input."""
    initializers = []
    if default is not None:
        initializers.append(numpy_helper.from_array(np.array(default, dtype=np.int64), "axes"))
    graph = helper.make_graph(
        [helper.make_node("Unsqueeze", ["X", "axes"], ["Y"])],
        "runtime_unsqueeze",
        [
            helper.make_tensor_value_info("X", TensorProto.FLOAT, input_shape),
            helper.make_tensor_value_info("axes", TensorProto.INT64, [axes_length]),
        ],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, declared)],
        initializer=initializers,
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)


def unsqueeze_session(model):
    """Validate and run the graph without relying on runtime optimizations."""
    import onnxruntime as ort

    onnx.checker.check_model(model, full_check=True)
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    opts.intra_op_num_threads = 1
    return ort.InferenceSession(model.SerializeToString(), opts, providers=["CPUExecutionProvider"])


@pytest.mark.parametrize("default", [None, [0, 1]])
def test_unsqueeze_uses_runtime_axes_length_without_assuming_positions(default):
    inferred = shape_infer(runtime_unsqueeze(2, ["N", 3], default=default))
    dims = value_info_shape(inferred.graph.output[0])
    assert len(dims) == len(set(dims)) == 4
    assert all(isinstance(d, str) and d for d in dims)
    session = unsqueeze_session(inferred)
    data = np.arange(6, dtype=np.float32).reshape(2, 3)
    for axes in ([0, 1], [-1, 1]):
        feeds = {"X": data, "axes": np.array(axes, dtype=np.int64)}
        (result,) = session.run(None, feeds)
        np.testing.assert_array_equal(result, np.expand_dims(data, axis=tuple(axes)))


@pytest.mark.parametrize("producer", [None, "Add", "Cast"])
def test_unsqueeze_keeps_shape_data_dependent_on_runtime_axes(producer):
    """A runtime axis selects a row or column, even when it has a default."""
    nodes = [helper.make_node("Shape", ["X"], ["shape"])]
    initializers = []
    dtype = TensorProto.INT32 if producer == "Cast" else TensorProto.INT64
    if producer:
        initializers.append(helper.make_tensor("axis", dtype, [1], [0]))
        if producer == "Add":
            initializers.append(helper.make_tensor("zero", TensorProto.INT64, [1], [0]))
            nodes.append(helper.make_node("Add", ["axis", "zero"], ["axes"]))
        else:
            nodes.append(helper.make_node("Cast", ["axis"], ["axes"], to=TensorProto.INT64))
    axes = "axes" if producer else "axis"
    nodes.append(helper.make_node("Unsqueeze", ["shape", axes], ["expanded"]))
    nodes.append(helper.make_node("Neg", ["expanded"], ["Y"]))
    graph = helper.make_graph(
        nodes,
        "runtime_shape_data",
        [
            helper.make_tensor_value_info("X", TensorProto.FLOAT, [2, 3]),
            helper.make_tensor_value_info("axis", dtype, [1]),
        ],
        [helper.make_tensor_value_info("Y", TensorProto.INT64, [None, None])],
        initializer=initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
    inferred = shape_infer(model)
    session = unsqueeze_session(inferred)
    dims = value_info_shape(inferred.graph.output[0])
    assert len(dims) == 2 and all(isinstance(d, str) and d for d in dims)
    for axis in (0, 1):
        feeds = {"X": np.zeros((2, 3), dtype=np.float32)}
        if producer is None or axis != 0:
            feeds["axis"] = np.array([axis], dtype=np.int32 if producer == "Cast" else np.int64)
        (result,) = session.run(None, feeds)
        np.testing.assert_array_equal(result, np.expand_dims([-2, -3], axis=axis))


def test_unsqueeze_runtime_axes_preserves_known_dimensions():
    assert output_shape(runtime_unsqueeze(0, ["N", 3])) == ["N", 3]
    assert output_shape(runtime_unsqueeze(1, [])) == [1]
    for default in (None, [0]):
        model = runtime_unsqueeze("K", ["N", 3], [1, "N", 3], default)
        assert output_shape(model) == [1, "N", 3]


def test_unsqueezed_scalar_dimension_is_a_reshape_target():
    graph = helper.make_graph(
        [
            helper.make_node("Shape", ["X"], ["shape"]),
            helper.make_node("Gather", ["shape", "index"], ["dim"]),
            helper.make_node("Unsqueeze", ["dim", "axes"], ["target"]),
            helper.make_node("Reshape", ["X", "target"], ["Y"]),
        ],
        "Unsqueeze",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, ["N", 1])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [None])],
        [
            numpy_helper.from_array(np.array(0, dtype=np.int64), "index"),
            numpy_helper.from_array(np.array([0], dtype=np.int64), "axes"),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])

    assert output_shape(model) == ["N"]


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
        runtime_model = copy.deepcopy(model)
        if version.parse(ort.__version__) < version.parse("1.27"):
            # Older ONNX Runtime versions crash on negative axes.
            axes = next(attr for attr in runtime_model.graph.node[0].attribute if attr.name == "axes")
            axes.ints[:] = [axis % 4 for axis in axes.ints]
        sess = ort.InferenceSession(runtime_model.SerializeToString(), providers=["CPUExecutionProvider"])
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


def split_session(model):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    return ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])


@pytest.mark.parametrize("opset", [13, 18])
@pytest.mark.parametrize("transform", [shape_infer, onnxslim.slim])
def test_split_runtime_sizes_keep_independent_widths(opset, transform):
    graph = helper.make_graph(
        [helper.make_node("Split", ["x", "sizes"], ["a", "b"], axis=1)],
        "runtime_split_sizes",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, ["N", 6]),
            helper.make_tensor_value_info("sizes", TensorProto.INT64, [2]),
        ],
        [helper.make_tensor_value_info(name, TensorProto.FLOAT, ["N", None]) for name in ("a", "b")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)], ir_version=10)
    inferred = transform(copy.deepcopy(model))
    onnx.checker.check_model(inferred, full_check=True)
    assert [out.name for out in inferred.graph.output] == ["a", "b"]
    (n_a, width_a), (n_b, width_b) = [value_info_shape(out) for out in inferred.graph.output]
    assert n_a == n_b == "N"
    assert all(isinstance(w, str) and w != "N" for w in (width_a, width_b))
    assert not width_a or width_a != width_b

    original, actual = split_session(model), split_session(inferred)
    data = np.arange(12, dtype=np.float32).reshape(2, 6)
    for sizes in ([2, 4], [5, 1]):
        feeds = {"x": data, "sizes": np.array(sizes, dtype=np.int64)}
        for out, expected in zip(actual.run(None, feeds), original.run(None, feeds)):
            assert out.dtype == expected.dtype
            np.testing.assert_array_equal(out, expected)


def test_slim_keeps_split_width_dependent_on_runtime_sizes():
    graph = helper.make_graph(
        [
            helper.make_node("Split", ["x", "sizes"], ["a", "b", "c"], axis=-2),
            helper.make_node("Shape", ["a"], ["shape"]),
            helper.make_node("Gather", ["shape", "index"], ["width"]),
            helper.make_node("Identity", ["width"], ["output"]),
        ],
        "runtime_split_width",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 6, 3]),
            helper.make_tensor_value_info("sizes", TensorProto.INT64, [3]),
        ],
        [helper.make_tensor_value_info("output", TensorProto.INT64, [])],
        [numpy_helper.from_array(np.array(1, dtype=np.int64), "index")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=10)
    result = onnxslim.slim(model)
    onnx.checker.check_model(result, full_check=True)
    session = split_session(result)
    inputs = {i.name for i in session.get_inputs()}
    for sizes in ([1, 2, 3], [3, 1, 2]):
        feeds = {"x": np.zeros((2, 6, 3), np.float32), "sizes": np.array(sizes, np.int64)}
        (width,) = session.run(None, {k: feeds[k] for k in inputs})
        assert width.shape == () and width.dtype == np.int64
        assert width.item() == sizes[0]


def test_slim_distinguishes_anonymous_width_from_literal_question_mark():
    graph = helper.make_graph(
        [helper.make_node("Relu", ["x"], ["y"])],
        "mixed_dimensions",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["N", "M", 0])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [None, "?", 0])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=10)
    onnx.checker.check_model(model, full_check=True)
    result = onnxslim.slim(model)
    onnx.checker.check_model(result, full_check=True)
    assert value_info_shape(result.graph.output[0]) == ["N", "?", 0]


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


def equal_where_model(first, second, picked, other):
    """Pick a size with Where, depending on whether two sizes are equal."""
    return helper.make_model(
        helper.make_graph(
            [
                helper.make_node("Shape", ["x"], ["shape"]),
                helper.make_node("Gather", ["shape", "zero"], ["rows"]),
                helper.make_node("Gather", ["shape", "one"], ["columns"]),
                helper.make_node("Div", ["columns", "two"], ["half"]),
                helper.make_node("Equal", [first, second], ["same"]),
                helper.make_node("Where", ["same", picked, other], ["size"]),
                helper.make_node("Expand", ["fill", "size"], ["y"]),
            ],
            "equal-where",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["N", "L"])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [None])],
            [
                numpy_helper.from_array(np.array([value], dtype=np.int64), name)
                for name, value in (("zero", 0), ("one", 1), ("two", 2), ("four", 4), ("unset", -1))
            ]
            + [numpy_helper.from_array(np.ones(1, dtype=np.float32), "fill")],
        ),
        opset_imports=[helper.make_opsetid("", 18)],
        ir_version=8,
    )


@pytest.mark.parametrize("second, matching_shape", [("four", (4, 4)), ("rows", (4, 4)), ("zero", (3, 0))])
def test_slim_keeps_equal_on_sizes_that_may_match(second, matching_shape):
    """Two sizes can be equal at runtime although their symbolic expressions differ. A size can also be zero."""
    import onnxruntime as ort

    model = equal_where_model("columns", second, "one", "columns")

    original, slimmed = (
        ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"])
        for m in (model, onnxslim.slim(copy.deepcopy(model)))
    )

    for shape, size in ((matching_shape, 1), ((3, 5), 5)):
        feeds = {"x": np.zeros(shape, dtype=np.float32)}
        assert original.run(None, feeds)[0].shape == (size,)
        assert slimmed.run(None, feeds)[0].shape == (size,)


@pytest.mark.parametrize(
    "first, second, expected",
    [("columns", "columns", 1), ("columns", "unset", "L"), ("half", "unset", "floor(L/2)")],
)
def test_equal_is_still_decided_when_the_sizes_allow_it(first, second, expected):
    """Exporters compare each target size with -1, which no tensor size can match."""
    assert output_shape(equal_where_model(first, second, "one", first)) == [expected]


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
        ("MaxPool", {"kernel_shape": [2], "strides": [1], "dilations": [3], "auto_pad": "SAME_UPPER"}, 2, 0),
        ("MaxPool", {"kernel_shape": [2], "strides": [1], "dilations": [3], "auto_pad": "SAME_LOWER"}, 2, 0),
        ("LpPool", {"kernel_shape": [2], "strides": [1], "dilations": [3], "auto_pad": "SAME_UPPER"}, 2, 0),
        ("MaxPool", {"kernel_shape": [2], "strides": [2], "dilations": [3], "auto_pad": "SAME_UPPER"}, 2, 0),
        ("MaxPool", {"kernel_shape": [4], "strides": [2], "dilations": [2], "auto_pad": "SAME_UPPER"}, 4, 1),
        ("MaxPool", {"kernel_shape": [2], "strides": [1], "dilations": [3], "auto_pad": "SAME_UPPER", "ceil_mode": 1}, 2, 0),
    ],
)
def test_symbolic_pool_shape_matches_onnxruntime(op_type, attrs, width, expected):
    model = unary_model(op_type, ["N", 3, "W"], **attrs)
    model.graph.output[0].type.tensor_type.elem_type = TensorProto.FLOAT
    dim = sympy.sympify(output_shape(model)[2], locals={"W": sympy.Symbol("W")})

    assert dim.subs("W", width) == expected

    # ONNX Runtime before 1.21 computes some of these sizes differently
    ort = pytest.importorskip("onnxruntime", minversion="1.21")
    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    real = session.run(None, {"input": np.zeros((1, 3, width), np.float32)})[0].shape[2]

    assert real == expected


def flatten_after_pool_model(op_type, **pool):
    return helper.make_model(
        helper.make_graph(
            [
                helper.make_node(op_type, ["x"], ["pooled"], **pool),
                helper.make_node("Shape", ["pooled"], ["shape"]),
                helper.make_node("Slice", ["shape", "zero", "one"], ["batch"]),
                helper.make_node("Slice", ["shape", "one", "four"], ["rest"]),
                helper.make_node("ReduceProd", ["rest"], ["features"], keepdims=1),
                helper.make_node("Concat", ["batch", "features"], ["target"], axis=0),
                helper.make_node("Reshape", ["pooled", "target"], ["y"]),
            ],
            "flatten-after-pool",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["N", 3, 5, 5])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["N", "features"])],
            [
                numpy_helper.from_array(np.array([value], dtype=np.int64), name)
                for name, value in (("zero", 0), ("one", 1), ("four", 4))
            ],
        ),
        opset_imports=[helper.make_opsetid("", 18)],
        ir_version=8,
    )


@pytest.mark.parametrize("op_type", ["MaxPool", "AveragePool", "LpPool"])
def test_slim_keeps_flatten_after_ceil_mode_pool_with_runtime_dependent_size(op_type):
    """ONNX and older ONNX Runtime versions count a last window in the end padding, newer ones do not."""
    import onnxruntime as ort

    model = flatten_after_pool_model(op_type, kernel_shape=[2, 2], strides=[2, 2], pads=[1, 1, 1, 1], ceil_mode=1)
    feeds = {"x": np.arange(150, dtype=np.float32).reshape(2, 3, 5, 5)}

    slimmed = onnxslim.slim(copy.deepcopy(model))

    onnx.checker.check_model(slimmed, full_check=True)
    # The size is still read from the pooled tensor, so the model does not depend on one runtime version
    assert "Shape" in [node.op_type for node in slimmed.graph.node]
    expected, actual = (
        ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, feeds)[0]
        for m in (model, slimmed)
    )
    np.testing.assert_allclose(actual, expected)


@pytest.mark.parametrize("auto_pad", ["SAME_UPPER", "SAME_LOWER"])
def test_slim_keeps_flatten_after_dilated_same_pool(auto_pad):
    """ONNX infers the size of the undilated kernel, ONNX Runtime returns a smaller output."""
    import onnxruntime as ort

    model = flatten_after_pool_model(
        "MaxPool", kernel_shape=[2, 2], strides=[1, 1], dilations=[2, 2], auto_pad=auto_pad
    )
    feeds = {"x": np.arange(150, dtype=np.float32).reshape(2, 3, 5, 5)}

    slimmed = onnxslim.slim(copy.deepcopy(model))

    onnx.checker.check_model(slimmed, full_check=True)
    expected, actual = (
        ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, feeds)[0]
        for m in (model, slimmed)
    )
    np.testing.assert_allclose(actual, expected)


@pytest.mark.parametrize("op_type", ["MaxPool", "AveragePool", "LpPool"])
def test_slim_still_folds_flatten_after_ceil_mode_pool_with_known_size(op_type):
    """The last window starts inside the input, so every runtime gives the same size."""
    model = flatten_after_pool_model(op_type, kernel_shape=[2, 2], strides=[2, 2], ceil_mode=1)

    slimmed = onnxslim.slim(copy.deepcopy(model))

    onnx.checker.check_model(slimmed, full_check=True)
    assert [node.op_type for node in slimmed.graph.node] == [op_type, "Reshape"]


def slice_and_flatten_model(start, end, step):
    """Slices the dynamic first axis of `x` and flattens the result through its shape."""
    return helper.make_model(
        helper.make_graph(
            [
                helper.make_node("Slice", ["x", "start", "end", "axis", "step"], ["sliced"]),
                helper.make_node("Shape", ["sliced"], ["shape"]),
                helper.make_node("ReduceProd", ["shape"], ["size"], keepdims=1),
                helper.make_node("Reshape", ["sliced", "size"], ["y"]),
            ],
            "slice-flatten",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["N", 3])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [None])],
            [
                numpy_helper.from_array(np.array([value], dtype=np.int64), name)
                for name, value in (("start", start), ("end", end), ("axis", 0), ("step", step))
            ],
        ),
        opset_imports=[helper.make_opsetid("", 18)],
        ir_version=8,
    )


@pytest.mark.parametrize(
    "start, end, step",
    [
        (-4, 2**63 - 1, 1),
        (-4, 2**63 - 1, 2),
        (-4, -1, 1),
        (-(2**63), 3, 1),
        (-1, -4, -1),
        (3, -(2**63), -1),
        (2**63 - 1, 0, -1),
        (-1, -(2**63), -1),
        (-4, -(2**63), -2),
        (2**31 - 1, 2**31 - 1, -1),
        (2**63 - 1, 2**63 - 1, -1),
        (-2, 2**63 - 1, -1),
    ],
)
def test_slim_slices_a_symbolic_axis_like_onnxruntime(start, end, step):
    """A start or end outside the axis is moved to its first or last element.

    Going backwards, the largest integer as the end means that the slice runs to the first element.
    """
    import onnxruntime as ort

    model = slice_and_flatten_model(start, end, step)
    length = sympy.Symbol("N")
    inferred = shape_infer(copy.deepcopy(model))
    dim = sympy.sympify(value_info_shape(inferred.graph.value_info[0])[0], locals={"N": length})
    original, slimmed = (
        ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"])
        for m in (model, onnxslim.slim(copy.deepcopy(model)))
    )

    for size in (1, 2, 4, 7):
        feeds = {"x": np.arange(3 * size, dtype=np.float32).reshape(size, 3)}
        expected = original.run(None, feeds)[0]
        assert dim.subs(length, size) * 3 == len(expected)
        np.testing.assert_array_equal(slimmed.run(None, feeds)[0], expected)


@pytest.mark.parametrize(
    "start, end, step",
    [
        (0, 2**31 - 1, -1),
        (0, 2**63 - 1, -1),
        (0, -(2**63), -1),
        (-(2**63), 2**63 - 1, -2),
        (-1, -2, -1),
        (1, 0, -1),
        (2, -(2**63), -1),
        (-1, 2**63 - 1, -1),
        (-(2**31), 1, 1),
        (-(2**63), 1, 1),
        (-(2**63), 1, 2),
        (-(2**63), 2, 2),
    ],
)
def test_slim_slices_an_empty_axis_like_onnxruntime(start, end, step):
    """Backwards slices and slices with an open start give no elements when the axis is empty."""
    import onnxruntime as ort

    model = slice_and_flatten_model(start, end, step)
    original, slimmed = (
        ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"])
        for m in (model, onnxslim.slim(copy.deepcopy(model)))
    )

    for size in (0, 1, 4):
        feeds = {"x": np.arange(3 * size, dtype=np.float32).reshape(size, 3)}
        np.testing.assert_array_equal(slimmed.run(None, feeds)[0], original.run(None, feeds)[0])


@pytest.mark.parametrize("start, expected", [(-1, 1), (0, "N"), (2, "Max(0, N - 2)"), (-4, "Min(4, N)")])
def test_slice_to_the_end_keeps_simple_sizes(start, expected):
    model = helper.make_model(
        helper.make_graph(
            [helper.make_node("Slice", ["x", "start", "end"], ["y"])],
            "slice",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["N"])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [None])],
            [
                numpy_helper.from_array(np.array([start], dtype=np.int64), "start"),
                numpy_helper.from_array(np.array([2**63 - 1], dtype=np.int64), "end"),
            ],
        ),
        opset_imports=[helper.make_opsetid("", 18)],
    )

    assert output_shape(model) == [expected]


@pytest.mark.parametrize("start, end, expected", [(2**31 - 1, 2**31 - 1, 5), (2**63 - 1, 2**63 - 1, 5), (-7, -7, 1)])
def test_slice_backwards_over_a_known_axis_like_onnxruntime(start, end, expected):
    import onnxruntime as ort

    model = helper.make_model(
        helper.make_graph(
            [helper.make_node("Slice", ["x", "start", "end", "axis", "step"], ["y"])],
            "slice-backwards",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["N", 5])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [None, None])],
            [
                numpy_helper.from_array(np.array([value], dtype=np.int64), name)
                for name, value in (("start", start), ("end", end), ("axis", 1), ("step", -1))
            ],
        ),
        opset_imports=[helper.make_opsetid("", 18)],
        ir_version=8,
    )

    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    assert session.run(None, {"x": np.zeros((2, 5), dtype=np.float32)})[0].shape == (2, expected)
    assert output_shape(model) == ["N", expected]


@pytest.mark.parametrize("first_dim", ["N", 2])
@pytest.mark.parametrize(
    "start, end, step, expected",
    [
        (-7, -7, -1, ["N"]),
        (-(2**63), -(2**63), -1, ["N"]),
        (-7, 2**63 - 1, -2, ["N"]),
        (-1, 2**63 - 1, -1, [4, 3, "N"]),
        (-7, 2, 1, ["N", 3]),
        (-7, -7, 1, []),
    ],
)
def test_slice_of_shape_values_like_onnxruntime(start, end, step, expected, first_dim):
    """The values follow the same limits as the size, so the shape made from them is right too."""
    import onnxruntime as ort

    model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("Shape", ["x"], ["shape"]),
                helper.make_node("Slice", ["shape", "start", "end", "axis", "step"], ["sliced"]),
                helper.make_node("ConstantOfShape", ["sliced"], ["y"]),
            ],
            "slice-shape-values",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [first_dim, 3, 4])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
            [
                numpy_helper.from_array(np.array([value], dtype=np.int64), name)
                for name, value in (("start", start), ("end", end), ("axis", 0), ("step", step))
            ],
        ),
        opset_imports=[helper.make_opsetid("", 18)],
        ir_version=8,
    )

    assert output_shape(model) == [first_dim if dim == "N" else dim for dim in expected]
    for m in (model, onnxslim.slim(copy.deepcopy(model))):
        session = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"])
        feeds = {i.name: np.zeros((2, 3, 4), dtype=np.float32) for i in session.get_inputs()}
        assert session.run(None, feeds)[0].shape == tuple(2 if dim == "N" else dim for dim in expected)


def test_pad_18_applies_pads_in_explicit_axis_order():
    import onnxruntime as ort

    cases = (
        ([-1, 0], [2, 1, 3, 0], [3, 3, 9], ((1, 0), (0, 0), (2, 3))),
        (None, [1, 0, 2, 0, 0, 3], [3, 3, 9], ((1, 0), (0, 0), (2, 3))),
    )
    for axes, pads, expected_shape, numpy_pads in cases:
        inputs = ["input", "pads"]
        initializers = [numpy_helper.from_array(np.array(pads, dtype=np.int64), name="pads")]
        if axes is not None:
            inputs.extend(["", "axes"])
            initializers.append(numpy_helper.from_array(np.array(axes, dtype=np.int64), name="axes"))
        graph = helper.make_graph(
            [helper.make_node("Pad", inputs, ["output"])],
            "pad_axes",
            [helper.make_tensor_value_info("input", TensorProto.FLOAT, [2, 3, 4])],
            [helper.make_tensor_value_info("output", TensorProto.FLOAT, None)],
            initializer=initializers,
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=8)
        inferred = shape_infer(model)
        assert value_info_shape(inferred.graph.output[0]) == expected_shape
        onnx.checker.check_model(inferred, full_check=True)
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        opts.intra_op_num_threads = 1
        sess = ort.InferenceSession(inferred.SerializeToString(), opts, providers=["CPUExecutionProvider"])
        data = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
        np.testing.assert_array_equal(sess.run(None, {"input": data})[0], np.pad(data, numpy_pads))


def test_pad_18_preserves_symbolic_size_on_selected_axis():
    graph = helper.make_graph(
        [helper.make_node("Pad", ["input", "pads", "", "axes"], ["output"])],
        "pad_symbolic_axis",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["N", 3, "W"])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, None)],
        initializer=[
            numpy_helper.from_array(np.array([2, 3], dtype=np.int64), name="pads"),
            numpy_helper.from_array(np.array([-1], dtype=np.int64), name="axes"),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=8)

    assert output_shape(model) == ["N", 3, "W + 5"]


def test_pad_18_keeps_unaffected_axes_with_dynamic_pads():
    graph = helper.make_graph(
        [helper.make_node("Pad", ["input", "pads", "", "axes"], ["output"])],
        "pad_dynamic_pads",
        [
            helper.make_tensor_value_info("input", TensorProto.FLOAT, ["N", 3, "W"]),
            helper.make_tensor_value_info("pads", TensorProto.INT64, [2]),
        ],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, None)],
        initializer=[numpy_helper.from_array(np.array([-1], dtype=np.int64), name="axes")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=8)

    shape = output_shape(model)
    assert shape[:2] == ["N", 3]
    assert isinstance(shape[2], str) and shape[2] != "W"


def test_pad_18_uses_unknown_dims_for_symbolic_axes_from_shape():
    import onnxruntime as ort
    from onnxslim import slim

    graph = helper.make_graph(
        [
            helper.make_node("Shape", ["axis_selector"], ["axes"]),
            helper.make_node("Pad", ["input", "pads", "", "axes"], ["output"]),
            helper.make_node("Flatten", ["input"], ["flattened"], axis=1),
        ],
        "pad_symbolic_axes_from_shape",
        [
            helper.make_tensor_value_info("input", TensorProto.FLOAT, ["N", 3, "W"]),
            helper.make_tensor_value_info("axis_selector", TensorProto.FLOAT, ["A"]),
        ],
        [
            helper.make_tensor_value_info("output", TensorProto.FLOAT, [None, None, None]),
            helper.make_tensor_value_info("flattened", TensorProto.FLOAT, [None, None]),
        ],
        [numpy_helper.from_array(np.array([2, 3], dtype=np.int64), name="pads")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=8)
    onnx.checker.check_model(model, full_check=True)
    inferred = shape_infer(copy.deepcopy(model))
    onnx.checker.check_model(inferred, full_check=True)

    # Native inference can also guess Pad's rank, but does not preserve the
    # unrelated symbolic product. This ensures the pipeline did not fall back.
    output_dims = value_info_shape(inferred.graph.output[0])
    assert len(output_dims) == 3
    assert all(isinstance(dim, str) and dim for dim in output_dims)
    assert len(set(output_dims)) == 3
    assert value_info_shape(inferred.graph.output[1]) == ["N", "3*W"]

    slimmed = slim(model)
    onnx.checker.check_model(slimmed, full_check=True)
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(slimmed.SerializeToString(), opts, providers=["CPUExecutionProvider"])
    data = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    for axis in (1, 2):
        outputs = sess.run(None, {"input": data, "axis_selector": np.zeros(axis, dtype=np.float32)})
        numpy_pads = [(0, 0)] * 3
        numpy_pads[axis] = (2, 3)
        np.testing.assert_array_equal(outputs[0], np.pad(data, numpy_pads))
        np.testing.assert_array_equal(outputs[1], data.reshape(2, 12))


def test_squeeze_13_uses_dynamic_axes_length_for_result_rank():
    import onnxruntime as ort

    graph = helper.make_graph(
        [helper.make_node("Squeeze", ["input", "axes"], ["output"])],
        "squeeze_dynamic_axes",
        [
            helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 2, 1]),
            helper.make_tensor_value_info("axes", TensorProto.INT64, [1]),
        ],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, None)],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
    inferred = shape_infer(model)
    assert len(value_info_shape(inferred.graph.output[0])) == 2
    onnx.checker.check_model(inferred, full_check=True)
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(inferred.SerializeToString(), opts, providers=["CPUExecutionProvider"])
    data = np.arange(2, dtype=np.float32).reshape(1, 2, 1)
    for axis in (0, -1):
        out, = sess.run(None, {"input": data, "axes": np.array([axis], dtype=np.int64)})
        np.testing.assert_array_equal(out, np.squeeze(data, axis=axis))


@pytest.mark.parametrize(("axes_length", "declared_shape"), [(0, [2]), ("K", ["N"])])
def test_squeeze_13_preserves_declared_shape_for_empty_or_symbolic_axes_length(
    axes_length, declared_shape
):
    graph = helper.make_graph(
        [helper.make_node("Squeeze", ["input", "axes"], ["output"])],
        "squeeze_runtime_axes_with_declared_shape",
        [
            helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 2]),
            helper.make_tensor_value_info("axes", TensorProto.INT64, [axes_length]),
        ],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, declared_shape)],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
    onnx.checker.check_model(model, full_check=True)

    inferred = shape_infer(model)

    onnx.checker.check_model(inferred, full_check=True)
    assert value_info_shape(inferred.graph.output[0]) == declared_shape


@pytest.mark.parametrize("name", ["ReduceProd", "Flatten", "ReduceMean"])
def test_local_function_shape_uses_body_instead_of_builtin_name(name):
    """The local function always reduces axis 1, regardless of its name."""
    ort = pytest.importorskip("onnxruntime")
    opsets = [helper.make_opsetid("", 18)]
    function = helper.make_function(
        "local.test",
        name,
        ["x"],
        ["y"],
        [
            helper.make_node("Constant", [], ["axes"], value_ints=[1]),
            helper.make_node("ReduceMean", ["x", "axes"], ["y"], keepdims=0),
        ],
        opsets,
    )
    graph = helper.make_graph(
        [
            helper.make_node(name, ["X"], ["Y"], domain="local.test"),
            helper.make_node("Shape", ["Y"], ["dims"]),
            helper.make_node("ReduceProd", ["dims"], ["size"], keepdims=0),
            helper.make_node("Cast", ["size"], ["scale"], to=TensorProto.FLOAT),
            helper.make_node("Mul", ["X", "scale"], ["Z"]),
        ],
        "function_shape",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [2, 3, 4])],
        [helper.make_tensor_value_info("Z", TensorProto.FLOAT, [2, 3, 4])],
    )
    model = helper.make_model(
        graph,
        functions=[function],
        opset_imports=opsets + [helper.make_opsetid("local.test", 1)],
        ir_version=9,
    )
    from onnxslim.core.shape_inference import ShapeInferencer

    inferred = ShapeInferencer.infer_shapes(copy.deepcopy(model))
    result = next(vi for vi in inferred.graph.value_info if vi.name == "Y")
    assert value_info_shape(result) == [2, 4]

    data = np.arange(1, 25, dtype=np.float32).reshape(2, 3, 4)
    for candidate in (model, onnxslim.slim(copy.deepcopy(model))):
        onnx.checker.check_model(candidate, full_check=True)
        session = ort.InferenceSession(candidate.SerializeToString(), providers=["CPUExecutionProvider"])
        np.testing.assert_array_equal(session.run(None, {"X": data})[0], data * 8)
