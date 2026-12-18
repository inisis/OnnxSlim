import numpy as np
import onnx
import pytest
from onnx import helper, numpy_helper

from onnxslim import streaming


def make_model():
    x, y = [helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [512]) for name in ("x", "y")]
    weight = numpy_helper.from_array(np.arange(512, dtype=np.float32), "weight")
    weight.doc_string = "field after raw_data"
    bias = helper.make_tensor("bias", onnx.TensorProto.FLOAT, [1], [1.5])
    nodes = [helper.make_node("Mul", ["x", "weight"], ["tmp"]), helper.make_node("Add", ["tmp", "bias"], ["y"])]
    model = helper.make_model(helper.make_graph(nodes, "test", [x], [y], [weight, bias]), producer_name="test")
    model.metadata_props.add(key="test", value="saved")
    return model


def test_stream_inline(tmp_path, monkeypatch):
    model = make_model()
    expected = model.SerializeToString()
    path = tmp_path / "out.onnx"
    monkeypatch.setattr(streaming, "MIN_STREAM_SIZE", 1)
    monkeypatch.setattr(onnx, "save", lambda *args: pytest.fail("Unexpected fallback"))
    streaming.save_inline(model, path, 2048)
    assert path.read_bytes() == expected
    assert onnx.load(path) == model
    assert model.SerializeToString() == expected


def test_inaccurate_size_estimate(tmp_path, monkeypatch):
    model = make_model()
    path = tmp_path / "out.onnx"
    monkeypatch.setattr(streaming, "MIN_STREAM_SIZE", 1)
    streaming.save_inline(model, path, 127)
    assert path.read_bytes() == model.SerializeToString()
