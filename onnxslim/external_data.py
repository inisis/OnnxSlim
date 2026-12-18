"""Resolve external tensors relative to the model during a single slim invocation."""

from __future__ import annotations

import os
from contextlib import contextmanager
from contextvars import ContextVar

import onnx
from onnx import external_data_helper as external

from onnxslim.embedded import load_graph

# GraphSurgeon copies protos, so a mapping keyed by TensorProto identity would
# lose the source directory. Keep it scoped to this call, including nested calls.
source_dir = ContextVar("onnxslim_source_dir", default=None)
implicit_locations = ContextVar("onnxslim_implicit_locations", default=None)


def restore_inline(tensor):
    # Preserve presence of the optional data_location field on embedded weights.
    implicit = implicit_locations.get()
    info = external.ExternalDataInfo(tensor)
    if implicit and (info.location, info.offset) in implicit:
        tensor.ClearField("data_location")
    else:
        tensor.data_location = onnx.TensorProto.DEFAULT
    del tensor.external_data[:]


def materialize(tensor):
    directory = source_dir.get()
    if directory is not None and external.uses_external_data(tensor):
        external.load_external_data_for_tensor(tensor, directory)
        restore_inline(tensor)
    return tensor


def materialize_model(model):
    directory = source_dir.get()
    if directory is not None:
        if implicit_locations.get():
            for tensor in external._get_all_tensors(model):
                materialize(tensor)
        else:
            external.load_external_data_for_model(model, directory)
    return model


def load_model(path, *, defer_constants=False):
    if not hasattr(external, "_get_all_tensors") or not hasattr(external, "_get_initializer_tensors"):
        return onnx.load(path)
    model = load_graph(path, implicit_locations.get())
    # Constant folding promotes these attributes to streamable initializers.
    deferred = list(model.graph.initializer)
    if defer_constants:
        deferred.extend(
            node.attribute[0].t
            for node in model.graph.node
            if node.op_type == "Constant"
            and node.domain in ("", "ai.onnx")
            and len(node.attribute) == 1
            and node.attribute[0].name == "value"
            and node.attribute[0].HasField("t")
        )
    deferred_ids = {id(tensor) for tensor in deferred}
    for tensor in external._get_all_tensors(model):
        if id(tensor) not in deferred_ids:
            materialize(tensor)
    return model


def can_stream():
    return hasattr(external, "_open_external_data_fd") or hasattr(
        getattr(external, "c_checker", None), "_resolve_external_data_location"
    )


@contextmanager
def open_range(tensor):
    """Open the validated byte range for a single TensorProto."""
    directory = source_dir.get()
    info = external.ExternalDataInfo(tensor)
    # Use the path checks from the installed ONNX version.
    if hasattr(external, "_open_external_data_fd"):
        fd = external._open_external_data_fd(directory, info.location, tensor.name, True)
        source = os.fdopen(fd, "rb")
    elif hasattr(external.c_checker, "_resolve_external_data_location"):
        path = external.c_checker._resolve_external_data_location(directory, info.location, tensor.name)
        source = open(path, "rb")
    else:
        raise RuntimeError("No ONNX external data resolver")

    with source:
        size = os.fstat(source.fileno()).st_size
        offset = info.offset or 0
        length = size - offset if info.length is None else info.length
        if offset < 0 or length < 0 or offset + length > size:
            raise ValueError(f"Invalid external data range for {tensor.name}")
        source.seek(offset)
        yield source, length


def external_equal(left, right):
    """Compare external tensors exactly, stopping at the first differing block."""
    with open_range(left) as (a, length), open_range(right) as (b, other_length):
        if length != other_length:
            return False
        while length:
            count = min(length, 65536)
            x, y = a.read(count), b.read(count)
            if len(x) != count or len(y) != count:
                raise EOFError("Truncated external tensor")
            if x != y:
                return False
            length -= count
    # Preserve the existing name-independent comparison of non-payload fields.
    for field in left.DESCRIPTOR.fields:
        if field.name not in ("name", "external_data") and getattr(left, field.name) != getattr(right, field.name):
            return False
    return True


def prepare_shape_inference(model):
    """Keep weights deferred when ONNX only needs their type and dimensions."""
    if source_dir.get() is None:
        return
    pending = {w.name: w for w in model.graph.initializer if external.uses_external_data(w)}
    if not pending:
        return
    # Unknown operators and subgraphs can consume actual initializer values.
    # Shape inference can silently omit dimensions if they are unavailable.
    for node in model.graph.node:
        if any(attr.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS) for attr in node.attribute):
            materialize_model(model)
            return
        for index, name in enumerate(node.input):
            if name not in pending:
                continue
            if node.domain in ("", "ai.onnx") and (
                node.op_type in ("MatMul", "Gemm", "Conv", "ConvTranspose") or (node.op_type == "Gather" and index == 0)
            ):
                continue
            materialize(pending.pop(name))
