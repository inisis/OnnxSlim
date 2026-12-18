import numpy as np
import onnx
import pytest
from onnx import helper, numpy_helper

from onnxslim import embedded, slim
from onnxslim.external_data import implicit_locations, source_dir


def make_model():
    x, y = [helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [1, 32]) for name in ("x", "y")]
    first = numpy_helper.from_array(np.eye(32, dtype=np.float32), "first")
    first.doc_string = "after the payload"
    last = numpy_helper.from_array(np.full((32, 32), 2, np.float32), "last")
    last.data_location = onnx.TensorProto.DEFAULT
    nodes = [helper.make_node("MatMul", ["x", "first"], ["tmp"]), helper.make_node("MatMul", ["tmp", "last"], ["y"])]
    model = helper.make_model(
        helper.make_graph(nodes, "mixed", [x], [y], [first, last]), opset_imports=[helper.make_opsetid("", 17)]
    )
    model.ir_version = 9
    model.metadata_props.add(key="k", value="value")
    return model


@pytest.fixture(autouse=True)
def small_thresholds(monkeypatch):
    monkeypatch.setattr(embedded, "MIN_MODEL_SIZE", 1)
    monkeypatch.setattr(embedded, "MIN_WEIGHT_SIZE", 1024)


def test_index_mixed_initializers(tmp_path):
    model = make_model()
    typed = helper.make_tensor("typed", onnx.TensorProto.FLOAT, [1], [1.5])
    model.graph.initializer.insert(1, typed)
    path = tmp_path / "mixed.onnx"
    onnx.save(model, path)
    locations = set()
    indexed = embedded.load_graph(path, locations)
    assert indexed.metadata_props == model.metadata_props
    assert indexed.graph.initializer[1] == typed
    assert len(locations) == 1
    with path.open("rb") as f:
        for i in (0, 2):
            tensor = indexed.graph.initializer[i]
            assert not tensor.HasField("raw_data")
            info = onnx.external_data_helper.ExternalDataInfo(tensor)
            f.seek(info.offset)
            assert f.read(info.length) == model.graph.initializer[i].raw_data


def test_in_place_and_returned_model(tmp_path):
    path = tmp_path / "model.onnx"
    onnx.save(make_model(), path)
    expected = slim(onnx.load(path))
    assert slim(str(path)) == expected
    slim(str(path), str(path))
    assert path.read_bytes() == expected.SerializeToString()
    assert implicit_locations.get() is None
    assert source_dir.get() is None


@pytest.mark.parametrize("invalid", [b"\x3a\x7f", b"\x80" * 11, b"\x0b"])
def test_invalid_input_uses_standard_loader(tmp_path, monkeypatch, invalid):
    path = tmp_path / "invalid.onnx"
    path.write_bytes(invalid)
    fallback = object()
    monkeypatch.setattr(onnx, "load", lambda *a, **kw: fallback)
    assert embedded.load_graph(path, set()) is fallback


@pytest.mark.parametrize("fold", [True, False])
def test_constant_weight_round_trip(tmp_path, fold):
    model = make_model()
    graph = model.graph
    node = helper.make_node("Constant", [], ["first"], name="matrix", value=graph.initializer[0])
    graph.node.insert(0, node)
    del graph.initializer[0]
    path = tmp_path / "input.onnx"
    out = tmp_path / "output.onnx"
    onnx.save(model, path)
    indexed = embedded.load_graph(path, set())
    assert indexed.graph.node[0].attribute[0].t.external_data
    assert indexed.graph.initializer[0].external_data
    assert indexed.graph.node[0].name == "matrix"
    options = {"skip_optimizations": [] if fold else ["constant_folding"]}
    expected = slim(onnx.load(path), **options)
    slim(str(path), str(out), **options)
    path.unlink()
    assert onnx.load(out) == expected


def test_other_tensor_attributes_remain_inline(tmp_path):
    model = make_model()
    node = helper.make_node("Custom", [], ["first"], domain="custom", value=model.graph.initializer[0])
    model.graph.node.insert(0, node)
    path = tmp_path / "custom.onnx"
    onnx.save(model, path)
    assert embedded.load_graph(path, set()).graph.node[0] == node


def test_fallback_reads_reshape_shape_but_skips_matrix(tmp_path, monkeypatch):
    from onnxslim.core import shape_infer, SymbolicShapeInference

    model = make_model()
    model.graph.node[1].CopyFrom(helper.make_node("Reshape", ["tmp", "shape"], ["y"]))
    del model.graph.initializer[1]
    model.graph.initializer.append(numpy_helper.from_array(np.array([1, 32], dtype=np.int64), "shape"))
    model.graph.output[0].type.tensor_type.ClearField("shape")
    path = tmp_path / "model.onnx"
    onnx.save(model, path, save_as_external_data=True, location="weights.data", size_threshold=0)
    graph_only = onnx.load(path, load_external_data=False)

    def fallback(*args, **kwargs):
        raise ValueError("force ONNX fallback")

    monkeypatch.setattr(SymbolicShapeInference, "infer_shapes", fallback)
    monkeypatch.setattr("onnxslim.core.FORCE_ONNXRUNTIME_SHAPE_INFERENCE", False)
    token = source_dir.set(str(tmp_path))
    try:
        result = shape_infer(graph_only)
    finally:
        source_dir.reset(token)
    assert result.graph.initializer[0].external_data
    assert result.graph.initializer[1].HasField("raw_data")
    assert [d.dim_value for d in result.graph.output[0].type.tensor_type.shape.dim] == [1, 32]
