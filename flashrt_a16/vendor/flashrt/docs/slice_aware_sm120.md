# Progressive GEMM on SM120

Enable `FLASHRT_ENABLE_SLICE_SM120=ON` with `GPU_ARCH=120` and build target `flashrt_slice`. The target produces the active-plane BF16 MMA/GEMV library, its extracted device image, the fragment driver library and the policy-stage libraries. Existing FlashRT generation and FP4 paths retain their upstream entry points.

The source format consists of `int32[4, ceil(K/16), N]` base-first word planes and FP32 scale/zero tensors of shape `[ceil(K/128), N]`. Each word contains sixteen 2-bit digits. The encoder uses MoBiQuant's actual affine and progressive residual parameters. Register the original output bias once.

```python
from flash_rt.core.slice_aware import SliceAwareLinear

bank = SliceAwareLinear.from_packed_planes(words, scale, zero, in_features, bias)
bank.prepare((2, 4, 6, 8))
projections = {bits: bank.bind(bits) for bits in (2, 4, 6, 8)}
y4 = projections[4](x)
y8 = projections[8](x)
```

The activation shape, dtype and device propagate through the tensor API. Tensor-core arithmetic uses BF16 inputs and FP32 accumulation. Bank setup, binding and optional per-shape dispatch belong before timing and graph capture. A direct raw call accepts contiguous device buffers, row count, active width and stream. For allocator-managed PyTorch tensors, deterministic device stages can be instantiated and replayed by FlashRT through `flash_rt.core.interop_graph.StageGraph`; supply diffusion noise as a separate input.

`flash_rt.core.fragment_slice.FragmentSliceLinear` accepts the same canonical words. It can choose one fragment-interleaved bank per physical matrix, backed by the offline, SHA-verified catalog in `FLASHRT_FRAGMENT_CATALOG`. The FlashRT CUDA Driver loader prepares kernel handles, tensor maps, shared memory and reduction workspace. The exact selected symbol and tile are exposed by `describe`. Where a physical matrix cannot use that catalog, its preparation returns a direct native bank. Once prepared, a model retains one representation per physical matrix. Designate an immutable set of widths and token geometries before recording profiles.

The π0.5 native pointer pipeline integrates through `flash_rt.models.pi05.slice_gemm`. The VLA adapters additionally use the FlashRT normalization, activation and CogACT short-sequence attention stages in `flash_rt.models.cogact.slice_dit`. Calibrate and compare closed-loop policies separately when enabling approximate denoiser-stack reuse.
