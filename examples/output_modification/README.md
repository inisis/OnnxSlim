# Output Modification

## Introduction

OnnxSlim provides capabilities for modifying the output specifications of ONNX models.

This section explores techniques to customize the outputs, allowing for flexibility in handling diverse model requirements.

## Running the example

The numbers after `--outputs` (`591`, `739`, and `443`) are tensor names specific to this export of YOLOv5m. To find the names in your own model, list each node's output tensors:

```python
import onnx

model = onnx.load("yolov5m.onnx", load_external_data=False)
for node in model.graph.node:
    for name in node.output:
        if name:
            print(node.op_type, name)
```

Pass the names in the order you want them to appear in the output model. This replaces the original output list, so include any original outputs you want to keep:

```bash
onnxslim yolov5m.onnx slim.onnx --outputs 591 739 443
```

The slimmed model will look like this:

![../../image/output_modification.jpg](../../images/output_modification.jpg)
