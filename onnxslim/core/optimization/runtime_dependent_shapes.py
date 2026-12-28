import onnxslim.third_party.onnx_graphsurgeon as gs


def forget_runtime_dependent_shapes(graph, forgotten=None):
    """Forget stored sizes of ceil_mode pooling that differ between runtime versions, and all shapes computed from them.

    Shape inference keeps such a size unknown, but a model can already store one in its value info. The nodes of
    `graph` must be sorted.
    """
    forgotten = set() if forgotten is None else forgotten
    for node in graph.nodes:
        # A subgraph can read tensors of the outer graph
        from_subgraph = [forget_runtime_dependent_shapes(subgraph, forgotten) for subgraph in node.subgraphs()]
        if not (
            any(from_subgraph)
            or any(id(tensor) in forgotten for tensor in node.inputs)
            or _has_runtime_dependent_size(node)
        ):
            continue
        for tensor in node.outputs:
            forgotten.add(id(tensor))
            if isinstance(tensor, gs.Variable):
                tensor.shape = None
    return any(id(tensor) in forgotten for tensor in graph.outputs)


def _has_runtime_dependent_size(node):
    """Return True if a pooling output stores a size for which the last window would start in the end padding."""
    if node.op not in {"MaxPool", "AveragePool", "LpPool"} or not node.attrs.get("ceil_mode", 0):
        return False
    if node.attrs.get("auto_pad", "NOTSET") != "NOTSET":
        return False
    input_shape, output_shape = node.inputs[0].shape, node.outputs[0].shape
    if input_shape is None or output_shape is None:
        return False

    kernel_shape = node.attrs["kernel_shape"]
    rank = len(kernel_shape)
    strides = node.attrs.get("strides", [1] * rank)
    dilations = node.attrs.get("dilations", [1] * rank)
    pads = node.attrs.get("pads", [0] * (2 * rank))
    for i in range(rank):
        size = input_shape[i + 2]
        if not isinstance(size, int) or not isinstance(output_shape[i + 2], int):
            continue
        span = size + pads[i] + pads[i + rank] - (kernel_shape[i] - 1) * dilations[i] - 1
        last_window_start = -(-span // strides[i]) * strides[i]
        if last_window_start >= size + pads[i]:
            return True
    return False
