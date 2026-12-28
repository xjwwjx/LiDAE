# LiIA 12-04-v1

This standalone PyTorch front end includes the wavelet parameter generator,
local atmospheric light estimation and the five training filters. It uses
PyTorch, PyWavelets and EasyDict. Run the examples from the repository root.
The package does not modify the legacy MMDetection registry.

## Use with a detector

```python
from liia_1204 import LiIA1204

front = LiIA1204(
    init_cfg={"checkpoint": "pre1204.pth"},
    input_color="bgr",
    mean=[102.9801, 115.9465, 122.7717],
    std=[1., 1., 1.],
)
# Register front as a detector submodule before building the optimizer.
# In the detector forward pass, before the backbone:
# enhanced = front(batch_inputs, img_shapes=[s.img_shape[:2] for s in samples])
```

Match color order, mean and standard deviation to the detector preprocessor.
Without arguments the input and output use RGB floats in [0, 1] and the
predictor starts from random initialization. Supply an NCHW tensor. If the
detector pads images, pass each valid (height, width) to preserve the padding.

The optional checkpoint is a raw inner-module state dictionary. The common
pre-adaptation initialization used in Table II has SHA-256
`6ee3549f1a49e373c35669ee9c4508903340e85d5b90a6fcab6dbde500eab94a`.
It is distinct from a jointly trained detector checkpoint. This package does
not bundle weights, the feature block, or complete detector training configs.

For evaluation, load the jointly trained weights first. On an inference-only
copy call `front.eval().disable_contrast()`. This bypasses the fifth filter
in place. Use a fresh model to resume training.

## Optional FP32 inference

Build the CUDA kernel on Linux (adjust the architecture for your GPU):

```bash
nvcc -arch=sm_89 -O3 --shared -Xcompiler -fPIC liia_1204/fusion.cu -o liia_1204/fusion.so
python -m liia_1204.smoke --fast
```

```python
import torch
from liia_1204.fast import install

front = install(front.cuda().float().eval())
with torch.no_grad():
    # Example tensor for the BGR detector configuration above.
    image = torch.zeros(1, 3, 800, 1344, device="cuda")
    output = front(image, img_shapes=[(800, 1333)])
```

Installation disables contrast, captures CUDA graphs and replaces the filter
path in place. Use batch size one, FP32 without autocast and a single CUDA
stream. Keep the weights and device fixed after capture. The smoke test checks
padding and gradients, then compares two synthetic inputs against the unfused
path. Add `--checkpoint PATH` for a compatible initialization, or omit
`--fast` for the CPU test. The smoke test does not measure detection accuracy.
