# Input Shape Modification

Use `--input-shapes` to set concrete dimensions for existing inputs before
slimming. Pass one `INPUT_NAME:DIM0,DIM1,...` value per input. Find the exact
names and current dimensions with `onnxslim --inspect model.onnx`. The model
must support the dimensions you choose.

## Set an input shape

For example, to fix the shape of `cc` in a U-Net model:

```bash
onnxslim UNetModel-fp16.onnx slim.onnx --input-shapes cc:1,1,768
```

![Model with a fixed shape for the cc input](../../images/input_shape_modification.jpg)

## Verify a fixed-window audio model

Install `onnxslim` and `onnxruntime`, then download
[Silero VAD v6.3's 16 kHz ONNX model](https://raw.githubusercontent.com/snakers4/silero-vad/v6.3/src/silero_vad/data/silero_vad_16k_op15.onnx).
This example fixes the batch size to 1. The raw ONNX model receives 64
context samples followed by the current 512-sample audio frame, plus its
initial recurrent state and scalar sample rate.

Save one silent input and the corresponding state and sample rate:

```python
import numpy as np

np.save("frame.npy", np.zeros((1, 64 + 512), dtype=np.float32))
np.save("state.npy", np.zeros((2, 1, 128), dtype=np.float32))
np.save("rate.npy", np.array(16000, dtype=np.int64))
```

Run the shape change and compare the outputs before and after slimming:

```bash
onnxslim silero_vad_16k_op15.onnx silero-vad-fixed.onnx \
  --input-shapes input:1,576 state:2,1,128 \
  --model-check \
  --model-check-inputs input:frame.npy state:state.npy sr:rate.npy
```

`--input-shapes` changes the model's input dimensions. In contrast,
`--model-check-inputs` supplies values for this one comparison without
changing the graph's inputs. Before deployment, also check representative
audio and states from your own application.
