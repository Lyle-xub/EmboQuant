# MoBiQuant shared-plane GEMM

`humming.mobiquant.MoBiQuantLinear` implements a BF16-activation, FP32-accumulator GEMM for MoBiQuant QG128 on SM120. It stores four ordered W2 digit planes and one pair of group parameters. W2, W4, W6 and W8 select the first one, two, three or four planes from that allocation.

```python
from humming.mobiquant import MoBiQuantLinear

# planes: int32 [4, ceil(K / 16), N], little-endian W2 digits.
# s0, z0: original floating-point base scale and zero, [ceil(K / 128), N].
layer = MoBiQuantLinear.from_packed_planes(planes, s0, z0, K, bias).prepare()
y2 = layer(x, 2)
y8 = layer(x, 8)
```

Each plane uses Humming's native W2 tensor-core fragment permutation. The global-to-shared stage loads the active planes using asynchronous copies, or a single 4D TMA descriptor indexed by plane. The consumer reads plane fragments in warp order and constructs each weight prefix in registers. It forms the centered coefficient, applies the common affine parameters in BF16, and feeds the resulting fragment into the existing pipelined MMA accumulator. The epilogue omits the exponent adjustment used by Humming's ordinary unsigned W8 decoder because these fragments already represent physical weights.

The width is a host argument. Each prepared width has its own JIT specialization and view, and all the views start at the same data pointer. `prepare()` makes the variants available before graph capture. During inference only result tensors, per-stream reduction locks and any necessary activation padding are allocated. State dictionaries store one set of words, scale, center and optional bias. Odd dimensions are padded at packing time and cropped at the output.

The JIT configuration field `mobiquant_slices` selects the weight ABI per layer. Ordinary Humming layers can run between slice-aware calls in the same process. The launcher reads an optional CUBIN metadata symbol for the TMA layout, including support for ordinary older CUBINs without this symbol. The CUDA test `tests/kernels/test_mobiquant_slices.py` exercises both ABIs, all four depths, input/output tails and changed inputs to a captured graph.

### Bind measured projection schedules

Call `apply_slice_routes` after preparing the desired widths and before binding an eager projection or capturing a graph. Each route specifies the model, exact row count `T`, logical input/output sizes `K` and `M`, width, bias presence, two specialization flags and a Humming tuning configuration. Rows from other shapes, models and unprepared widths are skipped. The original schedule still covers neighboring token counts. Device migration or state-dict replacement requires re-preparing the bank and reapplying its measured routes.

```python
import json
from humming.mobiquant_dispatch import apply_slice_routes

layer.prepare((2, 4, 6, 8))
with open("frozen.json", encoding="utf-8") as handle:
    schedules = json.load(handle)
apply_slice_routes(layer, schedules["routes"], model="groot")
action_projection = layer(activations, 4)
```

`mobiquant_bulk=True` permits a single TMA box spanning the active digit-plane dimension. `mobiquant_zip=True` enables word-wise digit folding in the existing consumer warp. Both specializations consume the same device words, scales, center and bias as the original sliced operator. CUBIN metadata distinguishes the two TMA layouts. Measured dispatch decisions live outside the library and depend on the target device and projection shapes.

## Bound eager calls

```python
calls = {width: layer.bind(width) for width in (2, 4, 6, 8)}
y4 = calls[4](x)
y2 = calls[2](next_x)
```

Binding compiles a small PyTorch C++ extension on first use and captures the width's launch table and tensor references. It preserves the original prefix view and group parameters. The C++ call normalizes the input shape and dtype, uses the active PyTorch CUDA stream, runs the selected Humming GEMM, and returns a newly allocated result in the caller's shape and dtype. Reduction locks belong to each stream. The default prepared launcher retains the static B-side tensor-map geometry. Use `layer.bind(width, prepared=False)` to exercise the standard launcher through the same host binding. Run one warmup per stream and width before capturing these operations in an explicit CUDA graph. Ordinary eager calls issue the kernel directly. The callable refreshes its references after a state or device change. Forward hooks on the owning layer still use its module call path.
