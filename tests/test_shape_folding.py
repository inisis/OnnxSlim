import numpy as np
import onnx
import pytest

import onnxslim
import onnxslim.third_party.onnx_graphsurgeon as gs


class TestShapeFolding:
    """Test cases for fold_shape, fold_shape_gather, and fold_shape_slice functions
    with Shape node start/end attributes (opset 15+).
    """

    def test_fold_shape_without_start_end(self):
        """Test fold_shape with a basic Shape node (no start/end attributes)."""
        # Create input variable with known shape
        input_var = gs.Variable(name="input", dtype=np.float32, shape=(2, 3, 4, 5))

        # Create Shape node output
        shape_output = gs.Variable(name="shape_output", dtype=np.int64, shape=(4,))

        # Create Shape node
        shape_node = gs.Node(op="Shape", inputs=[input_var], outputs=[shape_output])

        # Create a dummy output using the shape
        final_output = gs.Variable(name="final_output", dtype=np.int64, shape=(4,))
        identity_node = gs.Node(op="Identity", inputs=[shape_output], outputs=[final_output])

        # Build graph
        graph = gs.Graph(nodes=[shape_node, identity_node], inputs=[input_var], outputs=[final_output])

        # Run fold_constants
        graph.fold_constants()
        graph.cleanup().toposort()

        # The shape should be folded to a constant [2, 3, 4, 5]
        # Check that Shape node is removed after folding
        shape_nodes = [n for n in graph.nodes if n.op == "Shape"]
        assert len(shape_nodes) == 0, "Shape node should be folded"

    def test_fold_shape_with_start_end(self):
        """Test fold_shape with Shape node having start and end attributes."""
        # Create input variable with known shape
        input_var = gs.Variable(name="input", dtype=np.float32, shape=(2, 3, 4, 5))

        # Create Shape node output (should output shape[1:3] = [3, 4])
        shape_output = gs.Variable(name="shape_output", dtype=np.int64, shape=(2,))

        # Create Shape node with start=1, end=3
        shape_node = gs.Node(
            op="Shape",
            inputs=[input_var],
            outputs=[shape_output],
            attrs={"start": 1, "end": 3},
        )

        # Create a dummy output using the shape
        final_output = gs.Variable(name="final_output", dtype=np.int64, shape=(2,))
        identity_node = gs.Node(op="Identity", inputs=[shape_output], outputs=[final_output])

        # Build graph
        graph = gs.Graph(nodes=[shape_node, identity_node], inputs=[input_var], outputs=[final_output])

        # Run fold_constants
        graph.fold_constants()
        graph.cleanup().toposort()

        # The shape should be folded to a constant [3, 4]
        shape_nodes = [n for n in graph.nodes if n.op == "Shape"]
        assert len(shape_nodes) == 0, "Shape node should be folded"

        # Verify the constant value
        for node in graph.nodes:
            for inp in node.inputs:
                if isinstance(inp, gs.Constant) and inp.name == "shape_output":
                    np.testing.assert_array_equal(inp.values, np.array([3, 4], dtype=np.int64))

    def test_fold_shape_with_negative_start(self):
        """Test fold_shape with Shape node having negative start index."""
        # Create input variable with known shape
        input_var = gs.Variable(name="input", dtype=np.float32, shape=(2, 3, 4, 5))

        # Create Shape node output (start=-2 means last 2 dims = [4, 5])
        shape_output = gs.Variable(name="shape_output", dtype=np.int64, shape=(2,))

        # Create Shape node with start=-2 (equivalent to start=2 for 4D tensor)
        shape_node = gs.Node(
            op="Shape",
            inputs=[input_var],
            outputs=[shape_output],
            attrs={"start": -2},
        )

        # Create a dummy output using the shape
        final_output = gs.Variable(name="final_output", dtype=np.int64, shape=(2,))
        identity_node = gs.Node(op="Identity", inputs=[shape_output], outputs=[final_output])

        # Build graph
        graph = gs.Graph(nodes=[shape_node, identity_node], inputs=[input_var], outputs=[final_output])

        # Run fold_constants
        graph.fold_constants()
        graph.cleanup().toposort()

        # The shape should be folded to a constant [4, 5]
        shape_nodes = [n for n in graph.nodes if n.op == "Shape"]
        assert len(shape_nodes) == 0, "Shape node should be folded"

    def test_fold_shape_gather_without_start_end(self):
        """Test fold_shape_gather with basic Shape + Gather pattern."""
        # Create input variable with known shape
        input_var = gs.Variable(name="input", dtype=np.float32, shape=(2, 3, 4, 5))

        # Create Shape node output
        shape_output = gs.Variable(name="shape_output", dtype=np.int64, shape=(4,))
        shape_node = gs.Node(op="Shape", inputs=[input_var], outputs=[shape_output])

        # Create Gather to get dimension at index 2 (should be 4)
        indices = gs.Constant(name="indices", values=np.array(2, dtype=np.int64))
        gather_output = gs.Variable(name="gather_output", dtype=np.int64, shape=())
        gather_node = gs.Node(
            op="Gather",
            inputs=[shape_output, indices],
            outputs=[gather_output],
            attrs={"axis": 0},
        )

        # Create a dummy output
        final_output = gs.Variable(name="final_output", dtype=np.int64, shape=())
        identity_node = gs.Node(op="Identity", inputs=[gather_output], outputs=[final_output])

        # Build graph
        graph = gs.Graph(
            nodes=[shape_node, gather_node, identity_node],
            inputs=[input_var],
            outputs=[final_output],
        )

        # Run fold_constants
        graph.fold_constants()
        graph.cleanup().toposort()

        # Both Shape and Gather should be folded
        shape_nodes = [n for n in graph.nodes if n.op == "Shape"]
        gather_nodes = [n for n in graph.nodes if n.op == "Gather"]
        assert len(shape_nodes) == 0, "Shape node should be folded"
        assert len(gather_nodes) == 0, "Gather node should be folded"

    def test_fold_shape_gather_with_start_end(self):
        """Test fold_shape_gather with Shape node having start/end + Gather."""
        # Create input variable with known shape (2, 3, 4, 5)
        input_var = gs.Variable(name="input", dtype=np.float32, shape=(2, 3, 4, 5))

        # Create Shape node with start=1, end=3, output = [3, 4]
        shape_output = gs.Variable(name="shape_output", dtype=np.int64, shape=(2,))
        shape_node = gs.Node(
            op="Shape",
            inputs=[input_var],
            outputs=[shape_output],
            attrs={"start": 1, "end": 3},
        )

        # Create Gather to get dimension at index 1 of the sliced shape (should be 4)
        indices = gs.Constant(name="indices", values=np.array(1, dtype=np.int64))
        gather_output = gs.Variable(name="gather_output", dtype=np.int64, shape=())
        gather_node = gs.Node(
            op="Gather",
            inputs=[shape_output, indices],
            outputs=[gather_output],
            attrs={"axis": 0},
        )

        # Create a dummy output
        final_output = gs.Variable(name="final_output", dtype=np.int64, shape=())
        identity_node = gs.Node(op="Identity", inputs=[gather_output], outputs=[final_output])

        # Build graph
        graph = gs.Graph(
            nodes=[shape_node, gather_node, identity_node],
            inputs=[input_var],
            outputs=[final_output],
        )

        # Run fold_constants
        graph.fold_constants()
        graph.cleanup().toposort()

        # Both Shape and Gather should be folded
        shape_nodes = [n for n in graph.nodes if n.op == "Shape"]
        gather_nodes = [n for n in graph.nodes if n.op == "Gather"]
        assert len(shape_nodes) == 0, "Shape node should be folded"
        assert len(gather_nodes) == 0, "Gather node should be folded"

    def test_fold_shape_gather_with_negative_index(self):
        """Test fold_shape_gather with negative gather index."""
        # Create input variable with known shape
        input_var = gs.Variable(name="input", dtype=np.float32, shape=(2, 3, 4, 5))

        # Create Shape node with start=1 (output = [3, 4, 5])
        shape_output = gs.Variable(name="shape_output", dtype=np.int64, shape=(3,))
        shape_node = gs.Node(
            op="Shape",
            inputs=[input_var],
            outputs=[shape_output],
            attrs={"start": 1},
        )

        # Create Gather with index -1 (last element, should be 5)
        indices = gs.Constant(name="indices", values=np.array(-1, dtype=np.int64))
        gather_output = gs.Variable(name="gather_output", dtype=np.int64, shape=())
        gather_node = gs.Node(
            op="Gather",
            inputs=[shape_output, indices],
            outputs=[gather_output],
            attrs={"axis": 0},
        )

        # Create a dummy output
        final_output = gs.Variable(name="final_output", dtype=np.int64, shape=())
        identity_node = gs.Node(op="Identity", inputs=[gather_output], outputs=[final_output])

        # Build graph
        graph = gs.Graph(
            nodes=[shape_node, gather_node, identity_node],
            inputs=[input_var],
            outputs=[final_output],
        )

        # Run fold_constants
        graph.fold_constants()
        graph.cleanup().toposort()

        # Both Shape and Gather should be folded
        shape_nodes = [n for n in graph.nodes if n.op == "Shape"]
        gather_nodes = [n for n in graph.nodes if n.op == "Gather"]
        assert len(shape_nodes) == 0, "Shape node should be folded"
        assert len(gather_nodes) == 0, "Gather node should be folded"

    @pytest.mark.parametrize(
        ("indices", "expected"),
        [
            ([1, 3], [3, 5]),
            ([[1], [3]], [[3], [5]]),
            ([[1, -1], [1, 1]], [[3, 5], [3, 3]]),
            (np.empty((0, 2), dtype=np.int64), np.empty((0, 2), dtype=np.int64)),
        ],
    )
    def test_fold_shape_gather_preserves_indices_shape(self, indices, expected):
        """Gather can select static dimensions even when the full shape is dynamic."""
        x = gs.Variable("x", dtype=np.float32, shape=("N", 3, "H", 5))
        shape = gs.Variable("shape", dtype=np.int64, shape=(4,))
        index = gs.Constant("index", values=np.array(indices, dtype=np.int64))
        gathered = gs.Variable("gathered", dtype=np.int64, shape=index.shape)
        output = gs.Variable("output", dtype=np.int64, shape=index.shape)
        nodes = [
            gs.Node(op="Shape", inputs=[x], outputs=[shape]),
            gs.Node(op="Gather", inputs=[shape, index], outputs=[gathered]),
            gs.Node(op="Identity", inputs=[gathered], outputs=[output]),
        ]
        graph = gs.Graph(nodes=nodes, inputs=[x], outputs=[output])

        graph.fold_constants()

        assert isinstance(gathered, gs.Constant)
        assert gathered.values.dtype == np.int64
        assert gathered.values.shape == index.shape
        np.testing.assert_array_equal(gathered.values, expected)

    def test_fold_shape_slice_without_start_end(self):
        """Test fold_shape_slice with basic Shape + Slice pattern."""
        # Create input variable with known shape
        input_var = gs.Variable(name="input", dtype=np.float32, shape=(2, 3, 4, 5))

        # Create Shape node output
        shape_output = gs.Variable(name="shape_output", dtype=np.int64, shape=(4,))
        shape_node = gs.Node(op="Shape", inputs=[input_var], outputs=[shape_output])

        # Create Slice to get shape[1:3] = [3, 4]
        starts = gs.Constant(name="starts", values=np.array([1], dtype=np.int64))
        ends = gs.Constant(name="ends", values=np.array([3], dtype=np.int64))
        axes = gs.Constant(name="axes", values=np.array([0], dtype=np.int64))
        slice_output = gs.Variable(name="slice_output", dtype=np.int64, shape=(2,))
        slice_node = gs.Node(
            op="Slice",
            inputs=[shape_output, starts, ends, axes],
            outputs=[slice_output],
        )

        # Create a dummy output
        final_output = gs.Variable(name="final_output", dtype=np.int64, shape=(2,))
        identity_node = gs.Node(op="Identity", inputs=[slice_output], outputs=[final_output])

        # Build graph
        graph = gs.Graph(
            nodes=[shape_node, slice_node, identity_node],
            inputs=[input_var],
            outputs=[final_output],
        )

        # Run fold_constants
        graph.fold_constants()
        graph.cleanup().toposort()

        # Both Shape and Slice should be folded
        shape_nodes = [n for n in graph.nodes if n.op == "Shape"]
        slice_nodes = [n for n in graph.nodes if n.op == "Slice"]
        assert len(shape_nodes) == 0, "Shape node should be folded"
        assert len(slice_nodes) == 0, "Slice node should be folded"

    def test_fold_shape_slice_with_start_end(self):
        """Test fold_shape_slice with Shape node having start/end + Slice."""
        # Create input variable with known shape (2, 3, 4, 5)
        input_var = gs.Variable(name="input", dtype=np.float32, shape=(2, 3, 4, 5))

        # Create Shape node with start=1 (output = [3, 4, 5])
        shape_output = gs.Variable(name="shape_output", dtype=np.int64, shape=(3,))
        shape_node = gs.Node(
            op="Shape",
            inputs=[input_var],
            outputs=[shape_output],
            attrs={"start": 1},
        )

        # Create Slice to get shape_output[0:2] = [3, 4]
        starts = gs.Constant(name="starts", values=np.array([0], dtype=np.int64))
        ends = gs.Constant(name="ends", values=np.array([2], dtype=np.int64))
        axes = gs.Constant(name="axes", values=np.array([0], dtype=np.int64))
        slice_output = gs.Variable(name="slice_output", dtype=np.int64, shape=(2,))
        slice_node = gs.Node(
            op="Slice",
            inputs=[shape_output, starts, ends, axes],
            outputs=[slice_output],
        )

        # Create a dummy output
        final_output = gs.Variable(name="final_output", dtype=np.int64, shape=(2,))
        identity_node = gs.Node(op="Identity", inputs=[slice_output], outputs=[final_output])

        # Build graph
        graph = gs.Graph(
            nodes=[shape_node, slice_node, identity_node],
            inputs=[input_var],
            outputs=[final_output],
        )

        # Run fold_constants
        graph.fold_constants()
        graph.cleanup().toposort()

        # Both Shape and Slice should be folded
        shape_nodes = [n for n in graph.nodes if n.op == "Shape"]
        slice_nodes = [n for n in graph.nodes if n.op == "Slice"]
        assert len(shape_nodes) == 0, "Shape node should be folded"
        assert len(slice_nodes) == 0, "Slice node should be folded"

    def test_fold_shape_slice_with_step(self):
        """Test fold_shape_slice with Slice having step parameter."""
        # Create input variable with known shape
        input_var = gs.Variable(name="input", dtype=np.float32, shape=(2, 3, 4, 5, 6))

        # Create Shape node (output = [2, 3, 4, 5, 6])
        shape_output = gs.Variable(name="shape_output", dtype=np.int64, shape=(5,))
        shape_node = gs.Node(op="Shape", inputs=[input_var], outputs=[shape_output])

        # Create Slice to get shape[0:5:2] = [2, 4, 6]
        starts = gs.Constant(name="starts", values=np.array([0], dtype=np.int64))
        ends = gs.Constant(name="ends", values=np.array([5], dtype=np.int64))
        axes = gs.Constant(name="axes", values=np.array([0], dtype=np.int64))
        steps = gs.Constant(name="steps", values=np.array([2], dtype=np.int64))
        slice_output = gs.Variable(name="slice_output", dtype=np.int64, shape=(3,))
        slice_node = gs.Node(
            op="Slice",
            inputs=[shape_output, starts, ends, axes, steps],
            outputs=[slice_output],
        )

        # Create a dummy output
        final_output = gs.Variable(name="final_output", dtype=np.int64, shape=(3,))
        identity_node = gs.Node(op="Identity", inputs=[slice_output], outputs=[final_output])

        # Build graph
        graph = gs.Graph(
            nodes=[shape_node, slice_node, identity_node],
            inputs=[input_var],
            outputs=[final_output],
        )

        # Run fold_constants
        graph.fold_constants()
        graph.cleanup().toposort()

        # Both Shape and Slice should be folded
        shape_nodes = [n for n in graph.nodes if n.op == "Shape"]
        slice_nodes = [n for n in graph.nodes if n.op == "Slice"]
        assert len(shape_nodes) == 0, "Shape node should be folded"
        assert len(slice_nodes) == 0, "Slice node should be folded"


@pytest.mark.parametrize("end_pad", [-1, 0])
def test_reverse_pad_rows_without_onnxruntime(monkeypatch, end_pad):
    """DiffSinger builds ONNX pads by reversing rows of (begin, end) pairs."""
    import sys

    import onnxruntime as ort
    from onnx import TensorProto, helper, numpy_helper

    from onnxslim import slim

    def tensor(name, values):
        return numpy_helper.from_array(np.asarray(values, dtype=np.int64), name)

    nodes = [
        helper.make_node("ConstantOfShape", ["size"], ["zeros"], value=tensor("zero", [0])),
        helper.make_node("Concat", ["pair", "zeros"], ["flat"], axis=0),
        helper.make_node("Reshape", ["flat", "matrix"], ["rows"]),
        helper.make_node("Slice", ["rows", "start", "end", "axis", "step"], ["reversed"]),
        helper.make_node("Transpose", ["reversed"], ["cols"], perm=[1, 0]),
        helper.make_node("Reshape", ["cols", "vector"], ["pads"]),
        helper.make_node("Pad", ["data", "pads"], ["result"]),
    ]
    graph = helper.make_graph(
        nodes,
        "reverse_pad_rows",
        [helper.make_tensor_value_info("data", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("result", TensorProto.FLOAT, [1, 5 + end_pad])],
        [
            tensor("size", [2]),
            tensor("pair", [1, end_pad]),
            tensor("matrix", [-1, 2]),
            tensor("start", [-1]),
            tensor("end", [-np.iinfo(np.int64).max]),
            tensor("axis", [0]),
            tensor("step", [-1]),
            tensor("vector", [-1]),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    # Block runtime folding during simplification, then use ORT to check the result.
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "onnxruntime", None)
        simplified = slim(model)

    session = ort.InferenceSession(simplified.SerializeToString(), providers=["CPUExecutionProvider"])
    result = session.run(None, {"data": np.array([[1, 2, 3, 4]], dtype=np.float32)})[0]
    np.testing.assert_array_equal(result, [[0, 1, 2, 3, 4][: 5 + end_pad]])


def test_merge_after_folding_pad_vector_without_onnxruntime(monkeypatch):
    """A second model may reuse a name from the original padding subgraph."""
    import sys

    from onnx import TensorProto, helper, numpy_helper

    def tensor(name, values):
        return numpy_helper.from_array(np.asarray(values, dtype=np.int64), name)

    shared = "/Constant_1_output_0"
    graph = helper.make_graph(
        [
            helper.make_node("ConstantOfShape", ["size"], ["zeros"], value=tensor("zero", [0])),
            helper.make_node("Concat", [shared, "zeros"], ["pads"], axis=0),
            helper.make_node("Pad", ["x", "pads"], ["y"]),
        ],
        "pre",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2, 3])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2, 4])],
        [tensor("size", [2]), tensor(shared, [0, 0, 1, 0])],
    )
    pre = gs.import_onnx(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]))
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    pre.fold_constants().cleanup()
    pre = gs.export_onnx(pre)
    post = helper.make_graph(
        [
            helper.make_node("Constant", [], [shared], value=helper.make_tensor("max", TensorProto.FLOAT, [], [12.0])),
            helper.make_node("Clip", ["y", "", shared], ["z"]),
        ],
        "post",
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2, 4])],
        [helper.make_tensor_value_info("z", TensorProto.FLOAT, [1, 2, 4])],
    )
    merged = onnx.compose.merge_graphs(pre.graph, post, io_map=[("y", "y")])
    onnx.checker.check_model(helper.make_model(merged, opset_imports=[helper.make_opsetid("", 17)]))
    pads = next(t for t in merged.initializer if t.name == "pads")
    np.testing.assert_array_equal(numpy_helper.to_array(pads), [0, 0, 1, 0, 0, 0])


def _flatten_after_pool(in_branch, input_shape=("N", 3, 5, 5), **pool):
    """Build a pooling model whose flatten size is read after the Relu that follows the pooling."""
    flatten = [
        onnx.helper.make_node("Shape", ["relu"], ["shape"]),
        onnx.helper.make_node("Slice", ["shape", "one", "four"], ["rest"]),
        onnx.helper.make_node("ReduceProd", ["rest"], ["features"], keepdims=1),
        onnx.helper.make_node("Concat", ["unset", "features"], ["target"], axis=0),
        onnx.helper.make_node("Reshape", ["relu", "target"], ["flat"]),
    ]
    inputs = [onnx.helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, input_shape)]
    if in_branch:
        inputs.append(onnx.helper.make_tensor_value_info("condition", onnx.TensorProto.BOOL, []))
        flat = onnx.helper.make_tensor_value_info("flat", onnx.TensorProto.FLOAT, None)
        branch = onnx.helper.make_graph(flatten, "branch", [], [flat])
        flatten = [onnx.helper.make_node("If", ["condition"], ["y"], then_branch=branch, else_branch=branch)]
    else:
        flatten[-1].output[0] = "y"
    graph = onnx.helper.make_graph(
        [
            onnx.helper.make_node("MaxPool", ["x"], ["pooled"], **pool),
            onnx.helper.make_node("Relu", ["pooled"], ["relu"]),
            *flatten,
        ],
        "flatten-after-pool",
        inputs,
        [onnx.helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, ["N", "features"])],
        [
            onnx.numpy_helper.from_array(np.array([value], dtype=np.int64), name)
            for name, value in (("one", 1), ("four", 4), ("unset", -1))
        ],
    )
    return onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 18)], ir_version=8)


@pytest.mark.parametrize("stored_size, in_branch", [(3, False), (4, False), (4, True)])
def test_slim_does_not_fold_stored_sizes_that_depend_on_the_runtime(stored_size, in_branch):
    """ONNX and older ONNX Runtime versions return 4x4 here, newer ones 3x3. The model may store either."""
    ort = pytest.importorskip("onnxruntime")
    model = _flatten_after_pool(in_branch, ceil_mode=1, kernel_shape=[2, 2], strides=[2, 2], pads=[1, 1, 1, 1])
    model.graph.value_info.extend(
        onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, ["N", 3, stored_size, stored_size])
        for name in ("pooled", "relu")
    )
    before = model.SerializeToString()
    feeds = {"x": np.arange(150, dtype=np.float32).reshape(2, 3, 5, 5)}
    if in_branch:
        feeds["condition"] = np.array(True)

    slimmed = onnxslim.slim(model)

    assert model.SerializeToString() == before
    original_session, slimmed_session = (
        ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"]) for m in (model, slimmed)
    )
    np.testing.assert_array_equal(slimmed_session.run(None, feeds)[0], original_session.run(None, feeds)[0])
    slimmed_graph = slimmed.graph.node[-1].attribute[0].g if in_branch else slimmed.graph
    assert "Shape" in [node.op_type for node in slimmed_graph.node]


@pytest.mark.parametrize(
    "input_shape, stored",
    [(["N", 3, 5, 5], ["relu"]), (None, ["pooled", "relu"]), (["N", 3, "H", "W"], ["pooled", "relu"])],
    ids=["only-after-relu", "unknown-input", "symbolic-input"],
)
@pytest.mark.parametrize(
    "stored_size, pool",
    [
        (4, {"ceil_mode": 1, "kernel_shape": [2, 2], "strides": [2, 2], "pads": [1, 1, 1, 1]}),
        (5, {"auto_pad": "SAME_UPPER", "kernel_shape": [2, 2], "dilations": [2, 2]}),
        (3, {"auto_pad": "SAME_LOWER", "kernel_shape": [2, 2], "dilations": [2, 2], "strides": [2, 2]}),
    ],
    ids=["ceil-mode", "dilated-same", "dilated-strided-same"],
)
def test_slim_does_not_trust_sizes_stored_after_the_pooling(input_shape, stored, stored_size, pool):
    """A stored size can be wrong at runtime even if the pooling output or input has no known size to compare."""
    ort = pytest.importorskip("onnxruntime")
    model = _flatten_after_pool(False, input_shape, **pool)
    model.graph.value_info.extend(
        onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, ["N", 3, stored_size, stored_size])
        for name in stored
    )
    feeds = {"x": np.arange(150, dtype=np.float32).reshape(2, 3, 5, 5)}

    slimmed = onnxslim.slim(model)

    original_session, slimmed_session = (
        ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"]) for m in (model, slimmed)
    )
    np.testing.assert_array_equal(slimmed_session.run(None, feeds)[0], original_session.run(None, feeds)[0])
    assert "Shape" in [node.op_type for node in slimmed.graph.node]


@pytest.mark.parametrize(
    "input_shape, stored_size, pool",
    [
        (["N", 3, 5, 5], 3, {"ceil_mode": 1, "kernel_shape": [2, 2], "strides": [2, 2]}),
        (None, 3, {"ceil_mode": 1, "kernel_shape": [2, 2], "strides": [2, 2]}),
        (None, 3, {"ceil_mode": 1, "kernel_shape": [3, 3], "strides": [2, 2], "pads": [1, 1, 1, 1]}),
        (None, 5, {"auto_pad": "SAME_UPPER", "kernel_shape": [2, 2]}),
    ],
)
def test_slim_still_folds_stored_sizes_every_runtime_agrees_on(input_shape, stored_size, pool):
    model = _flatten_after_pool(False, input_shape, **pool)
    model.graph.value_info.extend(
        onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, ["N", 3, stored_size, stored_size])
        for name in ("pooled", "relu")
    )

    slimmed = onnxslim.slim(model)

    assert [node.op_type for node in slimmed.graph.node] == ["MaxPool", "Relu", "Reshape"]


if __name__ == "__main__":
    import sys

    sys.exit(
        pytest.main(
            [
                "-p",
                "no:warnings",
                "-v",
                "tests/test_shape_folding.py",
            ]
        )
    )
