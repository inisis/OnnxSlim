"""Write large inline ONNX models without building a second model-sized bytes object."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import onnx
from onnx import external_data_helper as external

from onnxslim.external_data import can_stream, materialize, materialize_model, open_range, restore_inline, source_dir

# Between 256 MiB and the ONNX 2 GiB limit the graph length occupies five varint bytes.
MIN_STREAM_SIZE = 1 << 28


def _varint(value: int) -> bytes:
    result = bytearray()
    while value >= 128:
        result.append((value & 127) | 128)
        value >>= 7
    result.append(value)
    return bytes(result)


def _tag(field_number: int) -> bytes:
    # Messages and bytes both use the length-delimited protobuf wire type.
    return _varint((field_number << 3) | 2)


def _split(message, field_number):
    """Let protobuf encode all fields except the large field, in field-number order."""
    before, after = {}, {}
    for field, value in message.ListFields():
        if field.number < field_number:
            before[field.name] = value
        elif field.number > field_number:
            after[field.name] = value
        else:
            payload = value
    cls = type(message)
    return cls(**before).SerializeToString(), payload, cls(**after).SerializeToString()


def _write_header(stream, tensor, length):
    field = onnx.TensorProto.RAW_DATA_FIELD_NUMBER
    prefix, raw, suffix = _split(tensor, field)
    if length is None:
        length = len(raw)
    header = prefix + _tag(field) + _varint(length)
    stream.write(_varint(len(header) + length + len(suffix)))
    stream.write(header)
    return raw, suffix


def _write_external(stream, tensor):
    """Copy one validated external byte range without constructing a raw_data string."""
    with open_range(tensor) as (source, length):
        inline = onnx.TensorProto()
        inline.CopyFrom(tensor)
        restore_inline(inline)
        inline.raw_data = b""
        _, suffix = _write_header(stream, inline, length)
        _copy_range(source, stream, length, tensor.name)
        stream.write(suffix)


def _copy_range(source, stream, length, name):
    # Avoid bouncing the entire sidecar through Python when supported.
    if length >= 1 << 20 and hasattr(os, "copy_file_range"):
        stream.flush()
        while length:
            try:
                copied = os.copy_file_range(source.fileno(), stream.fileno(), length)
            except OSError:
                break  # e.g. across filesystems
            if not copied:
                break
            length -= copied
    while length:
        chunk = source.read(min(length, 4 << 20))
        if not chunk:
            raise EOFError(f"Truncated external data for {name}")
        stream.write(chunk)
        length -= len(chunk)


def _write_tensor(stream, tensor, unknown_fields):
    stream.write(_tag(onnx.GraphProto.INITIALIZER_FIELD_NUMBER))
    unknown = len(unknown_fields(tensor))
    if external.uses_external_data(tensor) and source_dir.get() is not None:
        if not unknown and can_stream():
            _write_external(stream, tensor)
            return
        materialize(tensor)
    if not tensor.HasField("raw_data") or unknown:
        data = tensor.SerializeToString()
        stream.write(_varint(len(data)))
        stream.write(data)
        return

    raw, suffix = _write_header(stream, tensor, None)
    stream.write(raw)
    stream.write(suffix)


def save_inline(model: onnx.ModelProto, path, size: int):
    """Stream dense initializers one at a time, retaining the standard single-file format."""
    has_external = source_dir.get() is not None and any(external.uses_external_data(w) for w in model.graph.initializer)
    if (size < MIN_STREAM_SIZE and not has_external) or Path(path).suffix != ".onnx" or not model.graph.initializer:
        return onnx.save(materialize_model(model), path)

    try:
        from google.protobuf.unknown_fields import UnknownFieldSet
    except ImportError:
        return onnx.save(materialize_model(model), path)

    # Reconstructing messages from ListFields would discard unknown fields.
    if len(UnknownFieldSet(model)) or len(UnknownFieldSet(model.graph)):
        return onnx.save(materialize_model(model), path)

    # Write to a sibling first. An unavailable or truncated sidecar must not
    # destroy an existing output or truncate a file we are still reading.
    with tempfile.TemporaryDirectory(dir=Path(path).parent) as directory:
        temp_path = Path(directory) / "model.onnx"
        with temp_path.open("wb") as stream:
            complete = _write_model(model, stream, size, UnknownFieldSet)
        if complete:
            os.replace(temp_path, path)
        else:
            # The estimated tensor size can differ from the encoded graph size.
            onnx.save(materialize_model(model), path)


def save_external(model, path):
    """Stream external initializers into an independent output sidecar."""
    path = Path(path)
    location = path.name + ".data"
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        temp_path = Path(directory) / location
        with temp_path.open("wb") as stream:
            for tensor in external._get_initializer_tensors(model):
                offset = stream.tell()
                if external.uses_external_data(tensor):
                    with open_range(tensor) as (source, length):
                        _copy_range(source, stream, length, tensor.name)
                    # ONNX requires raw_data to be present when setting a location.
                    tensor.raw_data = b""
                elif tensor.HasField("raw_data"):
                    raw = tensor.raw_data
                    if sys.getsizeof(raw) < 1024:  # ONNX default externalization threshold
                        continue
                    length = len(raw)
                    stream.write(raw)
                    del raw
                else:
                    continue
                external.set_external_data(tensor, location, offset, length)
                tensor.ClearField("raw_data")
        os.replace(temp_path, path.parent / location)
    onnx.save(model, path)


def _write_model(model, stream, size, unknown_fields):
    field = onnx.ModelProto.GRAPH_FIELD_NUMBER
    prefix, graph, suffix = _split(model, field)
    nodes, weights, tail = _split(graph, onnx.GraphProto.INITIALIZER_FIELD_NUMBER)
    # ByteSize itself can serialize the full graph on some protobuf runtimes.
    # Reserve the length and fill it in after writing the actual bytes.
    reserved = len(_varint(size))
    stream.write(prefix)
    stream.write(_tag(field))
    offset = stream.tell()
    stream.write(bytes(reserved))
    stream.write(nodes)
    for weight in weights:
        _write_tensor(stream, weight, unknown_fields)
    stream.write(tail)
    length = _varint(stream.tell() - offset - reserved)
    stream.write(suffix)
    if len(length) == reserved:
        stream.seek(offset)
        stream.write(length)
        return True
    return False
