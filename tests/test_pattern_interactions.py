"""Exercise competing rewrites in every valid order of two small branches."""

from itertools import combinations

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper, numpy_helper

import onnxslim
import onnxslim.third_party.onnx_graphsurgeon as gs
from onnxslim.core.optimization import (
    dead_node_elimination,
    get_fusion_patterns,
    graph_fusion,
    subexpression_elimination,
    tie_weights,
)


def interleave(left, right):
    """Preserve each branch's dependencies while varying the order seen by find_matches."""
    positions = range(len(left) + len(right))
    for left_positions in combinations(positions, len(left)):
        a, b = iter(left), iter(right)
        yield [next(a) if i in left_positions else next(b) for i in positions]


def run(model, data):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])
    return session.run(None, {"X": data})


def check_interactions(nodes, weights, data, outputs):
    def info(name, shape):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)

    graph = helper.make_graph(
        nodes,
        "shared-producer",
        [info("X", data.shape)],
        [info(name, shape) for name, shape in outputs.items()],
        [numpy_helper.from_array(value, name) for name, value in weights.items()],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=7)
    onnx.checker.check_model(model, full_check=True)
    expected = run(model, data)
    order = [node.output[0] for node in nodes]

    def check(stage, candidate):
        try:
            onnx.checker.check_model(candidate, full_check=True)
            assert [out.name for out in candidate.graph.output] == list(outputs)
            actual = run(candidate, data)
            for name, before, after in zip(outputs, expected, actual):
                assert before.shape == after.shape, name
                assert before.dtype == after.dtype, name
                np.testing.assert_allclose(after, before, rtol=1e-5, atol=1e-6, err_msg=name)
        except Exception as exc:
            raise AssertionError(f"{stage} failed for node order {order}: {exc}") from exc

    # Supply intermediate shapes so the first fusion pass can match layout-only transposes.
    working = gs.import_onnx(onnx.shape_inference.infer_shapes(model))
    working.fold_constants().cleanup().toposort()
    check("constant folding", gs.export_onnx(working))
    graph_fusion(working, get_fusion_patterns())
    check("graph fusion", gs.export_onnx(working))
    for rewrite in (dead_node_elimination, subexpression_elimination, tie_weights):
        rewrite(working)
        working.cleanup(remove_unused_graph_inputs=True).toposort()
        check(rewrite.__name__, gs.export_onnx(working))

    # Also exercise the public pipeline, including repeated passes and shape inference.
    check("slim", onnxslim.slim(model))


@pytest.mark.parametrize("shared_output", [False, True])
def test_reshape_and_transpose_branches(shared_output):
    # The transpose becomes a pending Reshape that still reads R (#443).
    root = helper.make_node("Reshape", ["X", "shape"], ["R"])
    left = [helper.make_node("Reshape", ["R", "flat"], ["Y"])]
    right = [helper.make_node("Transpose", ["R"], ["Z"], perm=[1, 0, 2])]
    outputs = {"Y": [24], "Z": [1, 6, 4]}
    if shared_output:
        outputs["R"] = [6, 1, 4]
    weights = {"shape": np.array([6, 1, 4], dtype=np.int64), "flat": np.array([-1], dtype=np.int64)}
    data = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    for branches in interleave(left, right):
        check_interactions([root, *branches], weights, data, outputs)


@pytest.mark.parametrize("op", ["Mul", "Add"])
def test_conv_fusion_and_layout_branches(op):
    # Folding the channel scale or bias into Conv would also change the other branch.
    root = helper.make_node("Conv", ["X", "W"], ["C"])
    left = [helper.make_node(op, ["C", "param"], ["Y"])]
    right = [
        helper.make_node("Transpose", ["C"], ["T"], perm=[1, 0, 2, 3]),
        helper.make_node("Reshape", ["T", "flat"], ["F"]),
        helper.make_node("Relu", ["F"], ["Z"]),
    ]
    weights = {
        "W": np.arange(6, dtype=np.float32).reshape(3, 2, 1, 1),
        "param": np.array([2, 3, 4], dtype=np.float32).reshape(1, 3, 1, 1),
        "flat": np.array([-1], dtype=np.int64),
    }
    data = np.arange(-16, 16, dtype=np.float32).reshape(1, 2, 4, 4)
    for branches in interleave(left, right):
        check_interactions([root, *branches], weights, data, {"Y": [1, 3, 4, 4], "Z": [48]})


def test_dead_node_elimination_exposes_duplicate_branches():
    # Removing the identity makes both Relus read R. CSE must preserve both consumers.
    root = helper.make_node("Reshape", ["X", "shape"], ["R"])
    left = [
        helper.make_node("Identity", ["R"], ["I"]),
        helper.make_node("Relu", ["I"], ["A"]),
        helper.make_node("Neg", ["A"], ["Y"]),
    ]
    right = [
        helper.make_node("Relu", ["R"], ["B"]),
        helper.make_node("Abs", ["B"], ["Z"]),
    ]
    weights = {"shape": np.array([3, 2], dtype=np.int64)}
    data = np.arange(-3, 3, dtype=np.float32).reshape(2, 3)
    for branches in interleave(left, right):
        check_interactions([root, *branches], weights, data, {"Y": [3, 2], "Z": [3, 2]})
