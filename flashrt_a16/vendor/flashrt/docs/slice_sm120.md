# Progressive BF16 GEMM on SM120

Enable `FLASHRT_ENABLE_SLICE_SM120=ON` with `GPU_ARCH=120` in CMake, or build the two optional libraries from the source checkout.

```sh
CUDA_HOME=/usr/local/cuda-12.8 bash scripts/build_slice_sm120.sh
CUDA_HOME=/usr/local/cuda-12.8 bash scripts/build_fragment_sm120.sh
```

Both interfaces accept four base-first int32 planes with 16 little-endian two-bit digits in each word, float group parameters and one optional bias. For depth d = bits/2, concatenate the d prefix digits into q, most significant first. The reconstructed scalar is s0 × ((q + 0.5) / 4^(d−1) − z0). The kernels use QG128, BF16 activations and BF16 output. Scale and centered offset (2−z0)×s0 are rounded separately to BF16. Model bias is applied once. Four views use one allocation; loading a W4 view reads two resident W2 planes.

* `flash_rt.core.slice_aware.SliceAwareLinear` handles arbitrary positive K/N including partial packed words and unaligned outputs. It feeds FlashRT CUDA kernels with native BF16 MMA and async staging. The CUDA runtime and PyTorch bindings share the same raw function pointer.
* `flash_rt.core.fragment_slice.FragmentSliceLinear` uses precompiled progressive SM120 device programs on a fragment-interleaved bank. FlashRT repacks each physical weight once and owns the CUDA Driver launch, descriptors, current stream and stream-K workspace. An external catalog provides the shape plan, device code and SHA-256 identifiers. Set `FLASHRT_FRAGMENT_CATALOG` to its JSON file. Weight widths, bias, affine grouping and physical N/K must match the compiled ELF. K and N are padded physically to multiples of 128 and 64 by the optional policy-level staging adapter when needed. The generic factory uses canonical SliceAwareLinear for unsupported logical shapes.

```python
from flash_rt.core.fragment_slice import FragmentSliceLinear

bank = FragmentSliceLinear.from_packed_planes(
    words, scale, zero, input_channels, bias, model="pi05", rows=tokens
)
bank.prepare([2, 4, 6, 8])
w4 = bank.bind(4)
output = w4(activations)
metadata = bank.describe(activations, 4)

# For FlashRT's preallocated, contiguous BF16 arena on the current device.
bank.launch_into(x_device_ptr, output_device_ptr, tokens, 6, cuda_stream_ptr)
```

Capture a full policy with stable inputs after preparation. Each bound PyTorch call returns a fresh output. Raw arena callers own buffer lifetimes. Fragment selection first considers exact-token overrides, then the nearest calibrated token count for the identical physical K/N, model, bias and precision. T stays a dynamic argument in the device ABI. Capture receipts include the source token count, active width, cubin SHA and mangled symbol. Stream-K device scheduling can vary the accumulation order between calls.

The progressive fragment device programs and their packed layout originate from the Apache-2.0 Humming SM120 experiment. Generated sources, NVRTC shims, source headers, licenses and observed ELF identities are archived alongside the experiment. [Humming](https://github.com/vllm-project/humming)
