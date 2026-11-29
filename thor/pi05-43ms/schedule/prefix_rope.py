"""Use FlashRT's existing vectorized RoPE/KV append for the FP8 prefix."""
from contextlib import contextmanager
from unittest.mock import patch

from flash_rt import flash_rt_kernels
import native_router


def vector_rope(qkv, rope, q, k, v, rows, q_width, k_width, head, stride, cache_offset, cache_stride, stream):
    if (q_width, k_width, head, stride) != (2048, 256, 256, 2560):
        raise ValueError("Vectorized prefix RoPE expects eight query heads and one key/value head")
    if min(rows, cache_stride) <= 0 or cache_offset < 0 or cache_stride < k_width:
        raise ValueError("Invalid vectorized prefix RoPE cache geometry")
    if (qkv | rope | q | k | v) % 16 or (cache_offset | cache_stride) % 8:
        raise ValueError("FlashRT vectorized RoPE buffers must be 16-byte aligned")
    code = flash_rt_kernels.qkv_split_rope_kvcache_fp16_vec(
        qkv, rope, q, k, v, rows, q_width, k_width, head, stride, cache_offset, cache_stride, stream)
    if code:
        raise ValueError(f"FlashRT vectorized RoPE failed with status {code}")


class PrefixRope:
    def __init__(self):
        self.launches = 0

    @contextmanager
    def capture(self, router):
        wrap = native_router.route_wrap
        owner = self

        class Kernels:
            def __init__(self, original):
                self.original = original

            def __getattr__(self, name):
                return getattr(self.original, name)

            def qkv_split_rope_kvcache_fp16(self, *args):
                if router.slot is None or not 27 <= router.slot < 45:
                    raise ValueError("Vectorized prefix RoPE entered the wrong routing phase")
                vector_rope(*args)
                owner.launches += 1

        def install(function, stage, visit):
            native = wrap(function, stage, visit)
            if stage != "prefix":
                return native

            def execute(gemm, kernels, bufs, weights, dims, *args, **kwargs):
                if not kwargs.get("use_fp8", True):
                    raise ValueError("Vectorized RoPE is opt-in for the FP8 prefix only")
                return native(gemm, Kernels(kernels), bufs, weights, dims, *args, **kwargs)

            return execute

        with patch.object(native_router, "route_wrap", install):
            yield
