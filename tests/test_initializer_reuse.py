import numpy as np
import onnx
from onnx import helper, numpy_helper

import onnxslim.third_party.onnx_graphsurgeon as gs
from onnxslim import slim


def make_model():
    x, y = [helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [2]) for name in ("x", "y")]
    weights = [numpy_helper.from_array(np.full(2, i, np.float32), name) for i, name in enumerate(("b", "unused", "a"))]
    nodes = [helper.make_node("Add", ["x", "a"], ["tmp"]), helper.make_node("Mul", ["tmp", "b"], ["y"])]
    model = helper.make_model(
        helper.make_graph(nodes, "test", [x], [y], weights), opset_imports=[helper.make_opsetid("", 17)]
    )
    model.metadata_props.add(key="test", value="preserved")
    return model


def test_reuse_reorders_and_removes_initializers():
    model = make_model()
    b, _, a = model.graph.initializer
    graph = gs.import_onnx(model)
    expected = gs.export_onnx(graph)
    result = gs.export_onnx(graph, reuse_model=model)
    assert result is model
    assert result == expected
    assert result.graph.initializer[0] is a
    assert result.graph.initializer[1] is b
    onnx.checker.check_model(result)


def test_replaced_weight_same_name():
    model = make_model()
    b = model.graph.initializer[0]
    graph = gs.import_onnx(model)
    graph.tensors()["a"].values = np.array([9, 8], np.float32)
    expected = gs.export_onnx(graph)
    result = gs.export_onnx(graph, reuse_model=model)
    assert result == expected
    assert result.graph.initializer[1] is b
    np.testing.assert_array_equal(numpy_helper.to_array(result.graph.initializer[0]), [9, 8])


def test_slim_preserves_caller_weights(tmp_path):
    model = make_model()
    path = str(tmp_path / "model.onnx")
    onnx.save(model, path)
    original = model.SerializeToString()
    result = slim(model)
    assert result == slim(path)
    assert result is not model
    assert model.SerializeToString() == original


def test_lazy_comparison_checks_content_and_ignores_names():
    model = make_model()
    other = make_model()
    left = gs.import_onnx(model).tensors()["a"]
    right = gs.import_onnx(other).tensors()["a"]
    assert left == right
    other.graph.initializer[-1].raw_data = bytes(8)
    assert left != right
    assert right == gs.import_onnx(model).tensors()["b"]


def test_layer_norm_avoids_full_model_shape_inference(monkeypatch):
    from onnxslim.core import shape_infer

    x = helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, ["batch", 2])
    y = helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, None)
    weight = numpy_helper.from_array(np.ones(2, np.float32), "scale")
    node = helper.make_node("LayerNormalization", ["x", "scale"], ["y"])
    graph = helper.make_graph([node], "layer_norm", [x], [y], [weight])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])

    def unexpected_fallback(*args, **kwargs):
        raise AssertionError("LayerNormalization should not serialize the whole model for shape inference")

    monkeypatch.setattr(onnx.shape_inference, "infer_shapes", unexpected_fallback)
    assert shape_infer(model) is model
    assert model.graph.output[0].type == x.type
