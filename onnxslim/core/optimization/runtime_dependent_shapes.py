import onnxslim.third_party.onnx_graphsurgeon as gs


def forget_runtime_dependent_shapes(graph, forgotten=None):
    """Forget stored pooling sizes that differ between runtime versions, and all shapes computed from them.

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
    """Return True if ONNX and the ONNX Runtime versions can disagree about the output size of a pooling node.

    An input size that is not known counts as one they disagree about, if the attributes allow such a size.
    """
    if node.op not in {"MaxPool", "AveragePool", "LpPool"}:
        return False
    ceil_mode = node.attrs.get("ceil_mode", 0)
    auto_pad = node.attrs.get("auto_pad", "NOTSET")
    same = auto_pad.startswith("SAME")
    if not same and not (ceil_mode and auto_pad == "NOTSET"):
        return False

    kernel_shape = node.attrs["kernel_shape"]
    rank = len(kernel_shape)
    strides = node.attrs.get("strides", [1] * rank)
    dilations = node.attrs.get("dilations", [1] * rank)
    pads = node.attrs.get("pads", [0] * (2 * rank))
    input_shape = node.inputs[0].shape or [None] * (rank + 2)
    for i in range(rank):
        size = input_shape[i + 2] if isinstance(input_shape[i + 2], int) else None
        if same:
            # ONNX Runtime pads for the undilated kernel, so dilation shrinks the output
            extra = (kernel_shape[i] - 1) * (dilations[i] - 1)
            if extra >= strides[i]:
                return True
            # Less than one stride only matters when rounding down, and an output of one element stays as it is
            if extra and not ceil_mode and (size is None or size > strides[i]):
                return True
            continue
        dilated_kernel = (kernel_shape[i] - 1) * dilations[i] + 1
        if strides[i] + pads[i + rank] <= dilated_kernel:
            continue
        # The last window can start in the end padding. ONNX and older ONNX Runtime versions count it.
        if size is None:
            return True
        span = size + pads[i] + pads[i + rank] - dilated_kernel
        if -(-span // strides[i]) * strides[i] >= size + pads[i]:
            return True
    return False
