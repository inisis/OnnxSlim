"""Index large inline TensorProto payloads without copying them out of the input file."""

from __future__ import annotations

import mmap
from pathlib import Path

import onnx

MIN_MODEL_SIZE = 256 << 20
MIN_WEIGHT_SIZE = 1 << 20


class _UnsupportedWireFormat(Exception):
    """Defer unsupported encodings and validation errors to the ONNX loader."""


def _varint(data, pos, end):
    value = 0
    for shift in range(0, 70, 7):
        if pos >= end:
            break
        byte = data[pos]
        pos += 1
        value |= (byte & 127) << shift
        if byte < 128:
            return value, pos
    raise _UnsupportedWireFormat


def _ranges(data, start, end, field_number):
    """Yield (tag start, payload start, payload end) for a length-delimited field."""
    pos = start
    while pos < end:
        tag_start = pos
        tag, pos = _varint(data, pos, end)
        wire_type = tag & 7
        if wire_type == 0:
            _, pos = _varint(data, pos, end)
        elif wire_type == 1:
            pos += 8
        elif wire_type == 5:
            pos += 4
        elif wire_type == 2:
            size, pos = _varint(data, pos, end)
            if size > end - pos:
                raise _UnsupportedWireFormat
            if tag >> 3 == field_number:
                yield tag_start, pos, pos + size
            pos += size
        else:
            raise _UnsupportedWireFormat
        if pos > end:
            raise _UnsupportedWireFormat


def _constant(data, left, right):
    """Return a standard Constant node and the bounds of its single value tensor."""
    attrs = list(_ranges(data, left, right, onnx.NodeProto.ATTRIBUTE_FIELD_NUMBER))
    if len(attrs) != 1:
        return None
    tag, start, end = attrs[0]
    node = onnx.NodeProto.FromString(data[left:tag] + data[end:right])
    if node.op_type != "Constant" or node.domain not in ("", "ai.onnx"):
        return None
    tensors = list(_ranges(data, start, end, onnx.AttributeProto.T_FIELD_NUMBER))
    if len(tensors) != 1:
        return None
    tag, begin, stop = tensors[0]
    attr = node.attribute.add()
    attr.ParseFromString(data[start:tag] + data[stop:end])
    if attr.name != "value" or attr.type != onnx.AttributeProto.TENSOR:
        return None
    return node, begin, stop


def _parse(data, name, implicit_locations):
    # Protobuf itself decodes all metadata, typed values and nested graphs.
    graphs = list(_ranges(data, 0, len(data), onnx.ModelProto.GRAPH_FIELD_NUMBER))
    if len(graphs) != 1:
        raise _UnsupportedWireFormat
    tag, start, end = graphs[0]
    model = onnx.ModelProto.FromString(data[:tag] + data[end:])
    graph = model.graph
    cursor = start
    # Nodes and initializers can appear in any order on the wire.
    candidates = sorted(
        (tag, left, right, field)
        for field in (onnx.GraphProto.NODE_FIELD_NUMBER, onnx.GraphProto.INITIALIZER_FIELD_NUMBER)
        for tag, left, right in _ranges(data, start, end, field)
        if right - left >= MIN_WEIGHT_SIZE
    )
    for tag, left, end_field, field in candidates:
        right = end_field
        node = None
        if field == onnx.GraphProto.NODE_FIELD_NUMBER:
            constant = _constant(data, left, right)
            if constant is None:
                continue
            node, left, right = constant
        if right - left < MIN_WEIGHT_SIZE:
            continue
        raw = list(_ranges(data, left, right, onnx.TensorProto.RAW_DATA_FIELD_NUMBER))
        if len(raw) != 1:
            continue
        raw_tag, offset, stop = raw[0]
        if stop - offset < MIN_WEIGHT_SIZE:
            continue
        graph.MergeFromString(data[cursor:tag])
        if node is None:
            tensor = graph.initializer.add()
        else:
            graph.node.append(node)
            tensor = graph.node[-1].attribute[0].t
        tensor.ParseFromString(data[left:raw_tag] + data[stop:right])
        if tensor.external_data or tensor.data_location == onnx.TensorProto.EXTERNAL:
            raise _UnsupportedWireFormat
        if not tensor.HasField("data_location"):
            implicit_locations.add((name, offset))
        # Reuse ONNX's sidecar mechanism with the model itself as the source.
        tensor.raw_data = b""
        onnx.external_data_helper.set_external_data(tensor, name, offset, stop - offset)
        tensor.ClearField("raw_data")
        cursor = end_field
    graph.MergeFromString(data[cursor:end])
    return model


def load_graph(path, implicit_locations):
    path = Path(path)
    if path.suffix.lower() == ".onnx" and path.stat().st_size >= MIN_MODEL_SIZE and not path.is_symlink():
        try:
            with path.open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as data:
                return _parse(data, path.name, implicit_locations)
        except (OSError, OverflowError, _UnsupportedWireFormat):
            implicit_locations.clear()
    return onnx.load(str(path), load_external_data=False)
