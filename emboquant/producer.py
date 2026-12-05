"""Fused BF16 producers and a reusable graph-safe activation workspace."""

import ctypes as C
from dataclasses import dataclass
from functools import lru_cache

import torch

from ._buffers import buffer
from ._ops import check, lib, ptr, stream

_MODES = ("identity", "rmsnorm", "layernorm", "adaln", "geglu", "swiglu", "gelu",
          "geglu_tanh", "gelu_tanh", "silu", "swiglu_interleaved", "geglu_tanh_interleaved")


class _ProducerArgs(C.Structure):
    _fields_ = (
        [
            (name, C.c_void_p)
            for name in (
                "x",
                "aux",
                "weight",
                "bias",
                "shift",
                "mod_scale",
                "gate",
                "fp8",
                "row_scale",
                "fp4",
                "sfa",
                "value_out",
                "gate_out",
                "thresholds",
                "forced_bits",
                "route",
                "workspace",
            )
        ]
        + [(name, C.c_int32) for name in ("m", "k", "mode", "mod_rows")]
        + [
            ("eps", C.c_float),
            ("fp8_group_sums", C.c_void_p),
            ("fp8_layout", C.c_int32),
            ("x_stride", C.c_int64),
            ("aux_stride", C.c_int64),
            ("min_bits", C.c_int32),
            ("hadamard_block", C.c_int32),
            ("fp4_group_sums", C.c_void_p),
            ("crest_weight", C.c_void_p),
        ]
    )


@lru_cache(maxsize=1)
def _interface():
    api = lib()
    api.ms_producer_workspace.argtypes = [C.c_int]
    api.ms_producer_workspace.restype = C.c_uint64
    api.ms_produce.argtypes = [C.POINTER(_ProducerArgs), C.c_void_p]
    api.ms_produce.restype = C.c_int
    if hasattr(api, "ms_produce_siglip"):
        api.ms_produce_siglip.argtypes = api.ms_produce.argtypes
        api.ms_produce_siglip.restype = C.c_int
    if hasattr(api, "ms_produce_model_fp4"):
        api.ms_produce_model_fp4.argtypes = [C.POINTER(_ProducerArgs), C.c_int, C.c_void_p]
        api.ms_produce_model_fp4.restype = C.c_int
    if hasattr(api, "ms_produce_model_rows"):
        api.ms_produce_model_rows.argtypes = [C.POINTER(_ProducerArgs), C.c_int, C.c_void_p]
        api.ms_produce_model_rows.restype = C.c_int
    if hasattr(api, "ms_produce_model_rows_inference"):
        api.ms_produce_model_rows_inference.argtypes = api.ms_produce_model_rows.argtypes
        api.ms_produce_model_rows_inference.restype = C.c_int
    return api


@dataclass(frozen=True)
class Producer:
    """Buffers belong to one stream-ordered execution at a time."""

    x: torch.Tensor
    fp8: torch.Tensor | None
    row_scale: torch.Tensor | None
    fp4: torch.Tensor | None
    sfa: torch.Tensor | None
    value_out: torch.Tensor | None
    gate_out: torch.Tensor | None
    thresholds: torch.Tensor
    forced_bits: torch.Tensor | None
    route: torch.Tensor
    workspace: torch.Tensor
    fp8_group_sums: torch.Tensor | None
    fp8_layout: int
    fp4_group_sums: torch.Tensor | None
    _inputs: tuple
    _args: _ProducerArgs
    fp4_sums_layout: str = "row"
    model_fp4: bool = False
    summary_tiles: int = 1
    persistent_rows: bool = False
    gate_epilogue_output: bool = False
    score_forced_routes: bool = True
    hadamard_block: int = 0

    @property
    def summary_count(self):
        return (self.workspace.numel() - C.sizeof(C.c_uint32)) // 8


def prepare_producer(
    x,
    mode="identity",
    *,
    aux=None,
    weight=None,
    bias=None,
    shift=None,
    mod_scale=None,
    gate=None,
    eps=1e-5,
    thresholds=None,
    forced_bits=None,
    crest_weight=None,
    route=None,
    value_out=False,
    gate_out=None,
    fp8=True,
    fp4=True,
    fp4_sums=False,
    fp4_sums_layout="row",
    fp8_sums=False,
    fp8_layout="auto",
    min_bits=2,
    hadamard_block=0,
    model_fp4=False,
    persistent_rows=False,
    score_forced_routes=True,
    _gate_tile_summaries=0,
    shared_zeros=None,
    arena=None,
):
    """Allocate once before capture. The fusion computes all requested outputs.

    Norms optionally apply per-feature weight and bias. AdaLN then applies
    (1+mod_scale) and shift; gate_out broadcasts the current gate. GeGLU and
    SwiGLU multiply GELU(x) or SiLU(x) by aux. All producer inputs are BF16.

    FP8 defaults to packed MMA fragments with per-group activation sums for
    M <= 64. Use fp8_layout="row" for contiguous row-major FP8 bytes,
    and fp8_sums=True to emit their unscaled QG128 sums for MXFP8.
    The Humming IMMA engine accepts fp8_layout="int8" for signed INT8 MMA
    bytes with a symmetric per-row scale and the same fragment permutation.

    With fp4_sums=True the default FP4 group sums are contiguous FP32 rows.
    fp4_sums_layout="siglip" requests BF16 [M,16] sums in the correction
    MMA's swizzle for 256 or 512 rows of 1152 features.

    Each invocation scores the full transformed tensor as RMS plus the weighted
    crest factor (absmax/RMS, zero for a zero tensor). Supply three ascending thresholds
    for the current slot, or use the initial thresholds [2, 4, 6]. A contiguous
    one-element view into a larger route array selects the slot. A device
    forced_bits value of 2, 4, 6 or 8 overrides the computed route. Negative
    supported widths specify a precision floor. Inference can set
    score_forced_routes=False to bypass calibration summaries on the 50-row INT8 path.
    """
    if (
        not isinstance(x, torch.Tensor)
        or not x.is_cuda
        or x.ndim != 2
        or (not _gate_tile_summaries and (x.stride(1) != 1 or x.stride(0) < x.shape[1]))
    ):
        raise ValueError("x must be a row-major CUDA matrix with nonoverlapping rows")
    if x.dtype != torch.bfloat16 or min(x.shape) < 1:
        raise ValueError("x must contain a nonempty BF16 matrix")
    if _gate_tile_summaries and (
        _gate_tile_summaries < 1 or x.stride() != (0, 0) or mode != "identity"
        or not fp4_sums or fp8 or gate_out
    ):
        raise ValueError("gate epilogue requires an expanded scalar view and FP4 sums")
    if mode not in _MODES:
        raise ValueError(f"unknown producer mode {mode!r}")
    if mode in ("swiglu_interleaved", "geglu_tanh_interleaved") and x.stride(0) < 2 * x.shape[1]:
        raise ValueError("interleaved gated producer requires x.stride(0) >= 2 * K")
    if fp8_sums and not fp8:
        raise ValueError("fp8_sums requires FP8 output")
    if fp4_sums_layout not in ("row", "siglip"):
        raise ValueError("fp4_sums_layout must be row or siglip")
    if (fp4_sums or fp4_sums_layout == "siglip") and not fp4:
        raise ValueError("fp4_sums requires FP4 output")
    if not (fp8 or fp4):
        raise ValueError("select at least one quantized format")
    m, k = x.shape
    if fp4_sums_layout == "siglip" and (m not in (256, 512) or k != 1152):
        raise ValueError("siglip FP4 sums require M=256 or 512 and K=1152")
    device = x.device

    def validate(tensor, name, dtype, shapes):
        if not isinstance(tensor, torch.Tensor) or not (
            tensor.device == device
            and tensor.dtype == dtype
            and tensor.is_contiguous()
            and tuple(tensor.shape) in shapes
        ):
            raise ValueError(
                f"{name} must be contiguous {dtype} on {device} with shape in {shapes}"
            )

    for name, t in (("weight", weight), ("bias", bias)):
        if t is not None:
            if mode not in ("rmsnorm", "layernorm", "adaln"):
                raise ValueError(f"{name} requires a normalization mode")
            validate(t, name, x.dtype, [(k,)])
    if mode in ("geglu", "geglu_tanh", "swiglu"):
        if (
            not isinstance(aux, torch.Tensor)
            or aux.shape != (m, k)
            or aux.device != device
            or aux.dtype != x.dtype
            or aux.stride(1) != 1
            or aux.stride(0) < k
        ):
            raise ValueError("aux must be a row-major BF16 matrix matching x")
    elif aux is not None:
        raise ValueError("aux requires geglu or swiglu")

    mod_rows = 1
    if mode == "adaln":
        mod_shapes = [(k,), (1, k), (m, k)]
        for name, t in (("shift", shift), ("mod_scale", mod_scale), ("gate", gate)):
            if name != "gate" or t is not None:
                validate(t, name, x.dtype, mod_shapes)
        mod_rows = shift.numel() // k
        if any(t.numel() != shift.numel() for t in (mod_scale, gate) if t is not None):
            raise ValueError("shift, mod_scale, and gate must use the same row count")
    elif any(t is not None for t in (shift, mod_scale, gate)):
        raise ValueError("shift, mod_scale, and gate require adaln")
    if gate_out is None:
        gate_out = gate is not None
    if gate_out and gate is None:
        raise ValueError("gate_out requires an AdaLN gate")

    if min_bits not in (2, 4, 6, 8):
        raise ValueError("min_bits must be a supported precision")
    if hadamard_block not in (0, 16, 32, 128) or (hadamard_block and k % hadamard_block != 0):
        raise ValueError(f"unsupported hadamard_block={hadamard_block} for K={k}")
    if thresholds is None:
        thresholds = torch.tensor([2.0, 4.0, 6.0], device=device, dtype=torch.float32)
    validate(thresholds, "thresholds", torch.float32, [(3,)])
    if isinstance(forced_bits, int):
        if forced_bits not in (-8, -6, -4, -2, 0, 2, 4, 6, 8):
            raise ValueError("forced_bits must be zero or a signed supported bit width")
        forced_bits = torch.tensor([forced_bits], dtype=torch.int32, device=device)
    if forced_bits is not None:
        validate(forced_bits, "forced_bits", torch.int32, [(), (1,)])
    if crest_weight is not None:
        validate(crest_weight, "crest_weight", torch.float32, [(), (1,)])
    if route is None:
        route = buffer((1,), torch.int32, device, arena)
    else:
        validate(route, "route", torch.int32, [(), (1,)])
    api = _interface()
    k_pad = (k + 127) // 128 * 128
    if fp8_layout not in (
        "auto",
        "row",
        "mma",
        "int8",
        "int8_row",
        "int8_quad",
        "int8_tc",
    ):
        raise ValueError("fp8_layout must be auto, row, mma, int8, int8_row, int8_quad, or int8_tc")
    if fp8_layout in ("mma", "int8", "int8_row", "int8_quad", "int8_tc") and not fp8:
        raise ValueError("the MMA layout requires FP8 output")
    swizzled = fp8 and (
        fp8_layout in ("mma", "int8", "int8_quad") or (fp8_layout == "auto" and m <= 64)
    )
    layout_code = {"int8_row": 3, "int8": 2, "int8_quad": 4, "int8_tc": 5}.get(
        fp8_layout, int(swizzled)
    )
    fp8_shape = ((m + 15) // 16, k_pad // 32, 32, 16) if swizzled else (m, k_pad)
    fp8_out = buffer(fp8_shape, torch.uint8, device, arena) if fp8 else None
    sums = buffer((m, k_pad // 128), torch.float32, device, arena) if swizzled or fp8_sums else None
    if fp4_sums_layout == "siglip":
        sums4 = buffer((m, 16), torch.bfloat16, device, arena)
        if sums4.data_ptr() % 16:
            raise ValueError("siglip FP4 sums require a 16-byte aligned buffer")
    else:
        sums4 = buffer((m, k_pad // 128), torch.float32, device, arena) if fp4_sums else None
    scales = buffer((m,), torch.float32, device, arena) if fp8 else None
    fp4_out = buffer((m, k_pad // 2), torch.uint8, device, arena) if fp4 else None
    def initialized(kind, shape):
        if shared_zeros is None:
            return buffer(shape, torch.uint8, device, arena, zero=True)
        return shared_zeros(kind, shape, m)

    sfa = initialized("sfa", ((m + 127) // 128, k_pad // 64, 512)) if fp4 else None
    values = buffer((m, k), x.dtype, device, arena) if value_out else None
    gates = buffer((m, k), x.dtype, device, arena) if gate_out else None
    # The kernel automatically resets its row-arrival counter after every replay.
    norm = mode in ("rmsnorm", "layernorm")
    model_fp4 = bool(model_fp4 and not _gate_tile_summaries and fp4_sums and not fp8 and not value_out and not gate_out
                     and mode != "adaln" and m >= 64 and k <= (4096 if norm else 16384)
                     and k % 4 == 0 and x.stride(0) % 4 == 0 and x.data_ptr() % 8 == 0)
    tiles = (k + 2047) // 2048 if model_fp4 and not norm else 1
    # Each lane loads four aligned BF16 channels. A nonaligned caller or a
    # shape without a register schedule keeps its existing producer layout.
    inputs = (x, aux, weight, bias, shift, mod_scale, gate)
    persistent_rows = bool(
        persistent_rows and not _gate_tile_summaries
        and ((fp4 and fp4_sums and not fp8) or (
            fp8 and not fp4 and ((m <= 64 and layout_code in (1, 4)) or
                                 (m in (177, 2048) and layout_code == 5))
        ))
        and k in (256, 320, 720, 768, 960, 1024, 1152, 1440, 1536, 2048, 2176, 2560, 3072,
                  4096, 4304, 6144, 8192, 11008, 16384)
        and x.stride(0) % 4 == 0 and (aux is None or aux.stride(0) % 4 == 0)
        and all(t is None or t.data_ptr() % 8 == 0 for t in (*inputs, values, gates))
    )
    if fp4 or (m == 50 and layout_code == 4):
        row_blocks = 60
    elif m in (177, 2048) and layout_code == 5:
        row_blocks = 40
    else:
        row_blocks = 20
    summary_count = _gate_tile_summaries or (min(m, row_blocks) if persistent_rows else m * tiles)
    workspace = initialized("router", (api.ms_producer_workspace(summary_count),))
    args = _ProducerArgs(
        *(
            ptr(t)
            for t in (
                *inputs,
                fp8_out,
                scales,
                fp4_out,
                sfa,
                values,
                gates,
                thresholds,
                forced_bits,
                route,
                workspace,
            )
        ),
        m,
        k,
        _MODES.index(mode),
        mod_rows,
        eps,
        ptr(sums),
        layout_code,
        x.stride(0),
        0 if aux is None else aux.stride(0),
        min_bits,
        hadamard_block,
        ptr(sums4),
        ptr(crest_weight),
    )
    return Producer(
        x,
        fp8_out,
        scales,
        fp4_out,
        sfa,
        values,
        gates,
        thresholds,
        forced_bits,
        route,
        workspace,
        sums,
        layout_code,
        sums4,
        (*inputs, crest_weight),
        args,
        fp4_sums_layout, model_fp4, tiles, persistent_rows, bool(_gate_tile_summaries), score_forced_routes,
        hadamard_block,
    )


def produce_into(producer):
    """Launch exactly one producer kernel on the caller's current CUDA stream."""
    with torch.cuda.device(producer.x.device):
        api = _interface()
        packed = producer.fp4_sums_layout == "siglip"
        if producer.gate_epilogue_output:
            raise ValueError("this activation is produced by the gate/up GEMM epilogue")
        if producer.persistent_rows:
            launch = api.ms_produce_model_rows
            if not producer.score_forced_routes and producer.x.shape[0] == 50 and producer.fp8_layout == 4:
                launch = getattr(api, "ms_produce_model_rows_inference", launch)
            check(launch(C.byref(producer._args), int(packed), stream(producer.x.device)))
        elif producer.model_fp4:
            check(api.ms_produce_model_fp4(C.byref(producer._args), int(packed), stream(producer.x.device)))
        else:
            launch = api.ms_produce_siglip if packed else api.ms_produce
            check(launch(C.byref(producer._args), stream(producer.x.device)))
    return producer


def activation_components(value):
    x = value.detach().float()
    rms = x.square().mean().sqrt()
    return rms, torch.where(rms > 0, x.abs().amax() / rms, 0.0)


def activation_score(value):
    rms, crest = activation_components(value)
    return rms + crest


def calibrate_thresholds(activations, quantiles=(0.30, 0.60, 0.85)):
    """Fit slot thresholds offline from representative transformed activation tensors."""
    scores = [activation_score(value) for value in activations]
    if not scores:
        raise ValueError("calibration requires at least one observation")
    scores = torch.stack(scores)
    if len(quantiles) != 3 or not (0 <= quantiles[0] <= quantiles[1] <= quantiles[2] <= 1):
        raise ValueError("supply three ascending quantiles in [0,1]")
    return torch.quantile(scores, scores.new_tensor(quantiles))
