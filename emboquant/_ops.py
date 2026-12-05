"""PyTorch-independent C ABI transport. Prepare once, enqueue on the current stream."""

import ctypes as C
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch

from ._buffers import buffer
from .config import (
    STREAM_K_ENGINES,
    COOPERATIVE_NVFP4_ENGINES, ENGINE_IDS, PERSISTENT_FLIP_ENGINES, REGISTER_NVFP4_ENGINES,
    UNARY_EPILOGUE_ENGINES,
    ComputeConfig, ThorTuningConfig,
)
from .tuner import (
    KernelChoice, cooperative_choices, default_tuner, supports_persistent_flip, supports_persistent_register,
    supports_transposed, supports_transposed_wide,
    supports_paged_e0m3, supports_stream_e0m3, supports_down_projection, supports_quad_prefetch,
)

_DEFAULT_COMPUTE = ComputeConfig()
_DEFAULT_TUNING = ThorTuningConfig()
ABI_VERSION = 6


class _Gemm(C.Structure):
    _fields_ = (
        [
            (name, C.c_void_p)
            for name in [
                "fp8",
                "row_scale",
                "fp4",
                "sfa",
                "planes",
                "scales",
                "neg_sz",
                "palette",
                "route",
                "bias",
                "residual",
                "out",
                "workspace",
            ]
        ]
        + [("workspace_bytes", C.c_uint64)]
        + [(name, C.c_int32) for name in ["m", "n", "k", "engine", "cta_group", "activation"]]
        + [
            ("fp8_group_sums", C.c_void_p),
            ("fp8_layout", C.c_int32),
            ("plane_rows", C.c_int32),
            ("fp4_group_sums", C.c_void_p),
        ]
    )


@lru_cache(maxsize=1)
def lib():
    path = os.environ.get("EMBOQUANT_LIBRARY") or (
        Path(__file__).resolve().parents[1] / "build" / "libemboquant_thor.so"
    )
    dll = C.CDLL(str(path))
    dll.ms_abi_version.argtypes = []
    dll.ms_abi_version.restype = C.c_uint32
    if dll.ms_abi_version() != ABI_VERSION:
        raise RuntimeError(f"Unsupported EmboQuant ABI in {path}")
    dll.ms_error_string.argtypes = [C.c_int]
    dll.ms_error_string.restype = C.c_char_p
    dll.ms_pack.argtypes = [C.c_void_p] * 6 + [C.c_int] * 5 + [C.c_void_p]
    dll.ms_pack.restype = C.c_int
    if hasattr(dll, "ms_pack_with_clip"):
        dll.ms_pack_with_clip.argtypes = [*dll.ms_pack.argtypes[:-1], C.c_float, C.c_void_p]
        dll.ms_pack_with_clip.restype = C.c_int
    if hasattr(dll, "ms_pack_transformed"):
        dll.ms_pack_transformed.argtypes = [*dll.ms_pack.argtypes[:-1], C.c_float, C.c_int, C.c_void_p]
        dll.ms_pack_transformed.restype = C.c_int
    dll.ms_skinny_workspace.argtypes = [C.c_int] * 3
    dll.ms_skinny_workspace.restype = C.c_uint64
    if hasattr(dll, "ms_stream_k_workspace"):
        dll.ms_stream_k_workspace.argtypes = [C.c_int] * 4
        dll.ms_stream_k_workspace.restype = C.c_uint64
    dll.ms_gemm.argtypes = [C.POINTER(_Gemm), C.c_void_p]
    dll.ms_gemm.restype = C.c_int
    if hasattr(dll, "ms_gemm_round_residual"):
        dll.ms_gemm_round_residual.argtypes = dll.ms_gemm.argtypes
        dll.ms_gemm_round_residual.restype = C.c_int
    if hasattr(dll, "ms_gate_up"):
        dll.ms_gate_up.argtypes = [C.POINTER(_Gemm), C.c_void_p, C.c_void_p]
        dll.ms_gate_up.restype = C.c_int
    return dll


def ptr(tensor):
    return 0 if tensor is None else tensor.data_ptr()


def stream(device):
    return torch.cuda.current_stream(device).cuda_stream


def check(code):
    if code:
        raise RuntimeError(f"EmboQuant CUDA error {code}: {lib().ms_error_string(code).decode()}")


@dataclass(frozen=True)
class GemmPlan:
    # Preserve ownership of every device pointer used by the C ABI.
    producer: object
    bank: object
    bias: object
    residual: object
    route: torch.Tensor
    out: torch.Tensor
    workspace: torch.Tensor
    _args: _Gemm
    gate_output: object = None
    round_residual: bool = False


def prepare_gemm(
    producer,
    bank,
    *,
    route=None,
    bias=None,
    residual=None,
    round_residual=False,
    out=None,
    compute=_DEFAULT_COMPUTE,
    tuning=_DEFAULT_TUNING,
    arena=None,
    workspace=None,
    tuner=None,
    gate_output=None,
):
    """Prepare a stream-local GEMM. Sequential Stream-K plans may share workspace."""
    m, k = producer.x.shape
    n = bank.n
    device = bank.planes.device
    if bank.k != k or producer.x.device != device:
        raise ValueError("bank and activation must share K and CUDA device")
    if getattr(bank, "hadamard_block", 0) != getattr(producer, "hadamard_block", 0):
        raise ValueError("bank and producer hadamard_block must match")
    choice = (
        (tuner or default_tuner()).choose(
            (m, n, k),
            activation=compute.activation,
            producer=producer,
            default_group=tuning.cta_group,
        )
        if compute.engine == "auto"
        else KernelChoice(compute.engine, tuning.cta_group)
    )
    if choice.engine in ("gate_up_e0m3", "persistent_gate_up_e0m3"):
        expected = 2 * ((m + 255) // 256) * (n // 256)
        if choice.engine == "persistent_gate_up_e0m3":
            if (m, k) not in ((526, 2048), (287, 4096), (149, 2048)):
                raise ValueError("unsupported persistent gate/up shape")
            expected = 2 * min(10, n // 256)
        if (choice.cta_group != 2 or gate_output is None or not gate_output.gate_epilogue_output
                or tuple(gate_output.x.shape) != (m, n // 2) or gate_output.x.device != device
                or not n or n % 256 or k > 4096 or producer.fp4_group_sums is None
                or producer.fp4_sums_layout != "row" or out is not None or residual is not None
                or getattr(gate_output, "hadamard_block", 0) not in (0, 16)
                or gate_output.summary_count != expected):
            raise ValueError("gate/up E0M3 requires a dedicated packed output and interleaved QG128 groups")
    elif gate_output is not None:
        raise ValueError("packed gate output requires the gate/up epilogue")
    if not choice.accepts(producer):
        raise ValueError("producer activation layout is incompatible with the selected engine")
    if round_residual and (residual is None or compute.activation != "identity" or choice.engine not in (
        "accurate_tc", "quad_transposed", "quad_transposed_wide",
        "quad_transposed_prefetch", "quad_transposed_shared",
    )):
        raise ValueError("BF16 residual rounding requires an identity A8 Tensor Core epilogue and a residual")
    skinny = choice.engine == "skinny"
    if skinny and m > 64:
        raise ValueError("skinny engine supports M <= 64")
    if choice.engine in ("register_nvfp4_stream_direct", "register_stream_e0m3_single") and (m < 64 or k > 1152):
        raise ValueError(f"{choice.engine} requires M >= 64 and K <= 1152")
    if choice.engine == "register_stream_e0m3_lifted" and (m < 64 or n % 8):
        raise ValueError("lifted E0M3 requires M >= 64 and N divisible by 8")
    if choice.engine == "register_stream_e0m3" and not supports_stream_e0m3(m, n, k, choice.cta_group):
        raise ValueError(f"unsupported streaming E0M3 shape {(m, n, k)} for CTA group {choice.cta_group}")
    if choice.engine in PERSISTENT_FLIP_ENGINES and not supports_persistent_flip(m, n, k, choice.cta_group):
        raise ValueError(f"unsupported persistent flip shape {(m, n, k)} for CTA group {choice.cta_group}")
    if choice.engine in ("quad_transposed_shared", "quad_transposed_prefetch") and not supports_quad_prefetch(
        m, n, k, shared=choice.engine == "quad_transposed_shared"
    ):
        raise ValueError(f"unsupported action shape {(m, n, k)} for {choice.engine}")
    if choice.engine in ("persistent_down_aligned", "persistent_down_stream_k"):
        if not supports_down_projection(m, n, k):
            raise ValueError(f"unsupported down projection {(m, n, k)} for {choice.engine}")
    elif choice.engine in COOPERATIVE_NVFP4_ENGINES and choice not in cooperative_choices(m, n, k):
        raise ValueError(f"unsupported shape {(m, n, k)} for {choice.engine} in CTA group {choice.cta_group}")
    if choice.engine == "register_stream_e0m3_batch" and m < 64:
        raise ValueError("register_stream_e0m3_batch requires M >= 64")
    if choice.engine in ("register_nvfp4_full_k", "register_stream_e0m3_batch") and (k + 127) // 128 != 9:
        raise ValueError(f"{choice.engine} requires nine QG128 groups")
    if choice.engine == "quad_transposed_wide" and not supports_transposed_wide(m, n, k):
        raise ValueError("quad_transposed_wide requires M <= 64 and N divisible by 32")
    groups = (k + 127) // 128
    paged = supports_paged_e0m3(m, k, choice.cta_group) or (
        32 <= m < 64 and choice.cta_group == 2 and groups <= 128 and groups % 2 == 0)
    if choice.engine == "persistent_register_e0m3_k256" and not paged:
        raise ValueError("paged K256 E0M3 requires a supported long-K 2-SM shape")
    if choice.engine in (
        "persistent_register_nvfp4", "persistent_register_pair", "persistent_register_e0m3",
    ) and not supports_persistent_register(k) and not (paged and choice.engine == "persistent_register_e0m3"):
        raise ValueError("persistent register NVFP4 requires an even QG128 count up to 32")
    if choice.engine == "quad_transposed" and not supports_transposed(m, n, k):
        raise ValueError("quad_transposed requires an aligned N and a supported token and QG128 group count")
    if compute.activation != "identity" and choice.engine not in UNARY_EPILOGUE_ENGINES:
        raise ValueError("UMMA epilogue supports bias and residual")
    route = producer.route if route is None else route
    if (
        route.device != device
        or route.dtype != torch.int32
        or route.numel() != 1
        or not route.is_contiguous()
    ):
        raise ValueError("route must be a single contiguous device int32")
    for tensor, shape in ((bias, (n,)), (residual, (m, n)), (out, (m, n))):
        if tensor is not None and (
            tensor.device != device
            or tensor.shape != shape
            or tensor.dtype != torch.bfloat16
            or not tensor.is_contiguous()
        ):
            raise ValueError(f"expected a contiguous BF16 tensor on {device} of shape {shape}")
    if out is None and gate_output is None:
        out = buffer((m, n), torch.bfloat16, device, arena)
    ws_bytes = lib().ms_skinny_workspace(m, n, k) if skinny else 0
    if choice.engine in STREAM_K_ENGINES:
        ws_bytes = lib().ms_stream_k_workspace(m, n, k, ENGINE_IDS[choice.engine])
    if workspace is None:
        workspace = buffer((ws_bytes,), torch.uint8, device, arena, zero=skinny)
    elif (
        not ws_bytes
        or workspace.device != device
        or workspace.dtype != torch.uint8
        or not workspace.is_contiguous()
        or workspace.nbytes < ws_bytes
        or workspace.data_ptr() % 16
    ):
        raise ValueError("shared workspace must be an aligned, sufficiently large CUDA uint8 buffer for this kernel")
    elif skinny:
        workspace.view(-1)[:ws_bytes].zero_()
    args = _Gemm(
        *(
            ptr(t)
            for t in (
                producer.fp8,
                producer.row_scale,
                producer.fp4,
                producer.sfa,
                bank.planes,
                bank.scales,
                bank.neg_sz,
                bank.palette,
                route,
                bias,
                residual,
                out,
                workspace,
            )
        ),
        ws_bytes,
        m,
        n,
        k,
        ENGINE_IDS[choice.engine],
        choice.cta_group,
        {"identity": 0, "gelu": 1, "silu": 2, "gelu_tanh": 4}[compute.activation],
        ptr(producer.fp8_group_sums),
        producer.fp8_layout,
        getattr(bank, "plane_rows", 0),
        ptr(producer.fp4_group_sums),
    )
    return GemmPlan(producer, bank, bias, residual, route, out, workspace, args, gate_output, round_residual)


def gemm_into(plan):
    """Enqueue one GEMM. Retain the plan until the final launch or replay completes.

    Each concurrent stream needs its own plan/workspace. Call wait_stream or
    wait_event when consuming buffers prepared or produced on another stream.
    """
    device = plan.bank.planes.device
    with torch.cuda.device(device):
        if plan.gate_output is not None:
            check(lib().ms_gate_up(C.byref(plan._args), C.byref(plan.gate_output._args), stream(device)))
            return plan.gate_output
        dll = lib()
        launch = dll.ms_gemm_round_residual if plan.round_residual else dll.ms_gemm
        check(launch(C.byref(plan._args), stream(device)))
    return plan.out
