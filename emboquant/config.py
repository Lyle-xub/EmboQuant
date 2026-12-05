"""Storage, compute and launch configuration for the shared Thor kernels."""

from dataclasses import dataclass
from typing import ClassVar


# Native MsGemm.engine values. The two runtime choices for engine 8 use
# different producer permutations and share one CUDA implementation.
ENGINE_IDS = {
    "auto": 0,
    "persistent_gate_up_e0m3": 77,
    "gate_up_e0m3": 76,  # Separate C entry point returning the packed hidden activation.
    "skinny": 1,
    "umma": 2,
    "humming": 3,
    "tma": 4,
    "humming_umma": 5,
    "persistent": 6,
    "centered": 7,
    "accurate": 8,
    "accurate_tc": 8,
    "mxf8": 9,
    "quad": 10,
    "persistent_i8": 11,
    "register_nvfp4": 12,
    "quad_split": 13,
    "humming_split": 14,
    "register_nvfp4_wide": 15,
    "register_nvfp4_single": 16,
    "quad_transposed": 17,
    "register_nvfp4_tma": 18,
    "register_nvfp4_stream": 19,
    "register_nvfp4_stream_direct": 20,
    "persistent_register_nvfp4": 21,
    "persistent_register_pair": 22,
    "quad_transposed_wide": 23,
    "register_nvfp4_full_k": 25,
    "persistent_register_e0m3": 26,
    "persistent_flip_nvfp4": 27,
    "persistent_flip_e0m3": 28,
    "persistent_flip_e0m3_single": 29,
    "persistent_flip_multicast": 30,
    "register_stream_e0m3": 31,
    "register_stream_e0m3_single": 32,
    "register_stream_e0m3_batch": 33,
    "persistent_flip_panel": 34,
    "persistent_register_async": 35,
    "register_stream_e0m3_split": 36,
    "persistent_flip_split_decode": 37,
    "register_stream_e0m3_overlap": 38,
    "persistent_flip_panel_k128": 39,
    "persistent_register_prefetch": 40,
    "persistent_flip_lookahead": 41,
    "register_stream_e0m3_kstream": 42,
    "persistent_register_wide": 43,
    "persistent_flip_wide": 44,
    "persistent_register_cached_x": 45,
    "persistent_flip_tail32": 46,
    "register_stream_e0m3_lookahead": 47,
    "persistent_flip_streaming": 48,
    "register_stream_e0m3_panel": 49,
    "persistent_register_tma_epilogue": 50,
    "persistent_register_rotated": 51,
    "persistent_flip_rotated": 52,
    "register_stream_e0m3_panel_lookahead": 53,
    "register_stream_e0m3_early": 54,
    "persistent_register_depth": 55,
    "persistent_register_stream_k": 56,
    "persistent_flip_paired208": 57,
    "register_stream_e0m3_early_deep": 58,
    "persistent_register_stream_k_compact": 59,
    "register_stream_e0m3_prime_direct": 60,
    "persistent_flip_stream_k": 61,
    "persistent_register_stream_k_149": 62,
    "register_stream_e0m3_startup": 63,
    "register_stream_e0m3_packed_sums": 64,
    "persistent_flip_cached_sfa": 65,
    "persistent_register_e0m3_k256": 66,
    "register_stream_e0m3_lifted": 67,
    "quad_transposed_prefetch": 68,
    "quad_transposed_shared": 69,
    "persistent_down_stream_k": 70,
    "persistent_down_aligned": 71,
}


PERSISTENT_FLIP_ENGINES = (
    "persistent_flip_nvfp4", "persistent_flip_e0m3", "persistent_flip_e0m3_single",
    "persistent_flip_multicast",
)

PANEL_RING_ENGINES = ("persistent_flip_panel", "persistent_flip_lookahead")
ASYNC_REGISTER_ENGINES = ("persistent_register_async", "persistent_register_prefetch", "persistent_register_rotated")
SIGLIP_STREAM_ENGINES = (
    "register_stream_e0m3_split", "register_stream_e0m3_overlap", "register_stream_e0m3_kstream",
    "register_stream_e0m3_lookahead", "register_stream_e0m3_early",
)

STREAM_K_ENGINES = (
    "persistent_register_stream_k", "persistent_register_stream_k_compact",
    "persistent_flip_stream_k", "persistent_register_stream_k_149", "persistent_down_stream_k",
)

COOPERATIVE_NVFP4_ENGINES = (
    *PANEL_RING_ENGINES, *ASYNC_REGISTER_ENGINES, *SIGLIP_STREAM_ENGINES,
    "persistent_flip_split_decode", "persistent_flip_panel_k128",
    "persistent_register_wide", "persistent_flip_wide", "persistent_register_cached_x", "persistent_flip_tail32",
    "persistent_flip_streaming", "persistent_flip_rotated", "register_stream_e0m3_panel", "persistent_register_tma_epilogue",
    "register_stream_e0m3_panel_lookahead", "persistent_register_depth",
    *STREAM_K_ENGINES, "persistent_down_aligned",
    "persistent_flip_paired208", "register_stream_e0m3_early_deep", "register_stream_e0m3_prime_direct",
    "register_stream_e0m3_startup", "register_stream_e0m3_packed_sums", "persistent_flip_cached_sfa",
)

REGISTER_NVFP4_ENGINES = (
    "register_nvfp4", "register_nvfp4_wide", "register_nvfp4_single", "register_nvfp4_tma",
    "register_nvfp4_stream", "register_nvfp4_stream_direct", "persistent_register_nvfp4",
    "persistent_register_pair", "register_nvfp4_full_k", "persistent_register_e0m3",
    "persistent_register_e0m3_k256", "register_stream_e0m3_lifted", *PERSISTENT_FLIP_ENGINES, "register_stream_e0m3", "register_stream_e0m3_single", "register_stream_e0m3_batch",
    *COOPERATIVE_NVFP4_ENGINES,
)


UNARY_EPILOGUE_ENGINES = (
    "skinny", "humming", "humming_split",
    "quad", "quad_split", "quad_transposed", "quad_transposed_wide",
    "quad_transposed_prefetch", "quad_transposed_shared",
    "accurate", "accurate_tc",
    *(
        e for e in REGISTER_NVFP4_ENGINES
        if not e.startswith("persistent_flip") and e != "persistent_down_stream_k"
    ),
)


@dataclass(frozen=True)
class SliceLayerConfig:
    chunk_rows: int = 512
    max_staging_bytes: int = 8 * 1024 * 1024
    weight_clip_ratio: float | None = None
    hadamard_block: int = 0
    group_size: ClassVar[int] = 128
    planes: ClassVar[int] = 4

    def __post_init__(self):
        if min(self.chunk_rows, self.max_staging_bytes) < 1:
            raise ValueError("staging limits must be positive")
        if self.weight_clip_ratio is not None and not 0 < self.weight_clip_ratio <= 1:
            raise ValueError("weight_clip_ratio must be in (0, 1]")
        if self.hadamard_block not in (0, 16, 32, 128):
            raise ValueError("hadamard_block must be 0, 16, 32 or 128")


@dataclass(frozen=True)
class ComputeConfig:
    engine: str = "auto"
    activation: str = "identity"

    def __post_init__(self):
        if self.engine not in ENGINE_IDS:
            raise ValueError("unknown GEMM engine")
        if self.activation not in ("identity", "gelu", "silu", "gelu_tanh"):
            raise ValueError("unknown epilogue activation")


@dataclass(frozen=True)
class ThorTuningConfig:
    cta_group: int = 1

    def __post_init__(self):
        if self.cta_group not in (1, 2):
            raise ValueError("cta_group must be 1 or 2")
