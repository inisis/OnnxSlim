import numpy as np
import onnx
import pytest
from onnx import external_data_helper, helper, numpy_helper

from onnxslim import slim, streaming
from onnxslim.external_data import can_stream, source_dir


def make_external(tmp_path):
    folder = tmp_path / "input"
    folder.mkdir()
    path = folder / "model.onnx"
    x, y = [helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [1, 32]) for name in ("x", "y")]
    weights = [
        numpy_helper.from_array(np.full((32, 32), v, dtype=np.float32), name) for v, name in enumerate(("a", "b"), 2)
    ]
    nodes = [helper.make_node("MatMul", ["x", "a"], ["tmp"]), helper.make_node("MatMul", ["tmp", "b"], ["y"])]
    model = helper.make_model(
        helper.make_graph(nodes, "test", [x], [y], weights), opset_imports=[helper.make_opsetid("", 17)]
    )
    model.ir_version = 9
    onnx.save(model, path, save_as_external_data=True, location="weights.data", size_threshold=0)
    return str(path)


@pytest.mark.parametrize("external", [True, False])
def test_copy_external_ranges(tmp_path, monkeypatch, external):
    path = make_external(tmp_path)
    expected = onnx.load(path)
    out = tmp_path / "output.onnx"
    with monkeypatch.context() as patch:
        patch.setattr(streaming, "MIN_STREAM_SIZE", 1)
        if can_stream():
            patch.setattr(
                external_data_helper, "load_external_data_for_tensor", lambda *a: pytest.fail("Unexpected eager read")
            )
        slim(path, str(out), save_as_external_data=external)
    assert source_dir.get() is None
    (tmp_path / "input" / "weights.data").unlink()
    assert bool(onnx.load(out, load_external_data=False).graph.initializer[0].external_data) == external
    assert list(onnx.load(out).graph.initializer) == list(expected.graph.initializer)
    onnx.checker.check_model(str(out))


def test_returned_model_is_self_contained(tmp_path):
    path = make_external(tmp_path)
    expected = onnx.load(path)
    result = slim(path)
    assert list(result.graph.initializer) == list(expected.graph.initializer)


def test_missing_unused_weight(tmp_path):
    path = make_external(tmp_path)
    model = onnx.load(path, load_external_data=False)
    unused = model.graph.initializer.add()
    unused.CopyFrom(model.graph.initializer[0])
    unused.name = "unused"
    next(x for x in unused.external_data if x.key == "location").value = "missing.data"
    onnx.save(model, path)
    assert len(slim(path).graph.initializer) == 2


def test_truncated_sidecar_preserves_output(tmp_path, monkeypatch):
    path = make_external(tmp_path)
    out = tmp_path / "output.onnx"
    out.write_bytes(b"existing")
    monkeypatch.setattr(streaming, "MIN_STREAM_SIZE", 1)
    (tmp_path / "input" / "weights.data").write_bytes(b"")
    with pytest.raises((ValueError, EOFError, RuntimeError)):
        slim(path, str(out))
    assert out.read_bytes() == b"existing"
    assert source_dir.get() is None


def test_weight_values_read_for_optimization(tmp_path):
    path = make_external(tmp_path)
    model = onnx.load(path, load_external_data=False)
    model.graph.node[0].op_type = "Mul"
    model.graph.node[1].op_type = "Add"
    for value in (model.graph.input[0], model.graph.output[0]):
        value.type.tensor_type.shape.dim[0].dim_value = 32
    onnx.save(model, path)
    expected = slim(onnx.load(path))
    out = tmp_path / "out.onnx"
    slim(path, str(out))
    assert onnx.load(out) == expected


def test_block_comparison_checks_late_difference(tmp_path):
    from onnxslim.external_data import external_equal

    if not can_stream():
        pytest.skip("ONNX does not expose external range access")
    a = np.zeros(20000, np.float32)
    b = a.copy()
    b[-1] = 1
    weights = [numpy_helper.from_array(x, name) for x, name in [(a, "a"), (a, "same"), (b, "b")]]
    model = helper.make_model(helper.make_graph([], "weights", [], [], weights))
    path = tmp_path / "weights.onnx"
    onnx.save(model, path, save_as_external_data=True, location="weights.data")
    first, same, last = onnx.load(path, load_external_data=False).graph.initializer
    token = source_dir.set(str(tmp_path))
    try:
        assert external_equal(first, same)
        assert not external_equal(first, last)
        assert not first.HasField("raw_data")
    finally:
        source_dir.reset(token)
