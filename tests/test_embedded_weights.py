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
