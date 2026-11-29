"""Selected-depth, single-stream QG128 to E4M3 projection on Thor SM110a."""

import ctypes as ct
from dataclasses import dataclass
import math
from statistics import median

import torch


P = ct.c_void_p
I = ct.c_int


def _load(path, name, args):
    fn = getattr(ct.CDLL(str(path)), name)
    fn.argtypes = args
    fn.restype = I
    return fn


def _call(fn, *args):
    code = fn(*args)
    if code:
        raise RuntimeError(f"{fn.__name__} returned 0x{code:x}")


@dataclass
class Bank:
    words: torch.Tensor
    scale: torch.Tensor
    center: torch.Tensor
    gains: torch.Tensor
    executed_bits: torch.Tensor
    cached: torch.Tensor | None
    previous: torch.Tensor | None

    @property
    def shape(self):
        return (self.words.shape[1], self.words.shape[2] * 16)


class NativeE4M3:
    """Prepare all banks before replay. The caller serializes access to one engine."""

    def __init__(self, pack_library, quant_library, gemm_library, max_rows=512, device="cuda"):
        self._gain = _load(pack_library, "live_qg128_gains", [P]*4 + [I, P])
        self._encode = _load(pack_library, "live_qg128_encode", [P]*10 + [I, P])
        self._quant = _load(quant_library, "thor_cog_fp8_quant", [P]*4 + [I, I, ct.c_float, I, P])
        self.vector_shapes = set()
        self._gemm = _load(gemm_library, "cogact_qkvo_gemm", [P]*3 + [I]*3 + [P, P, ct.c_size_t, P])
        self.gemm_by_shape = {}
        self.device = torch.empty(0, device=device).device
        self.max_rows = max_rows
        self.workspace = torch.empty(4*1024**2, device=self.device, dtype=torch.uint8)
        self.weight = self.workspace[:0]
        self.activation = self.workspace[:0]
        self.peaks = torch.empty(128, device=self.device, dtype=torch.float32)
        self.alpha = torch.empty(1, device=self.device, dtype=torch.float32)
        self.refresh = torch.empty(1, device=self.device, dtype=torch.int32)
        self.cached_bytes = 0
        self.peak_gain_bytes = 0
        self.started = False

    def register_activation(self, library, report):
        if self.started or report["gpu"]!=torch.cuda.get_device_name(self.device):
            raise ValueError("Choose activation kernels on the matching GPU before capture")
        self._vector_quant = _load(library,"thor_cog_fp8_quant",[P]*4+[I,I,ct.c_float,I,P])
        for row in report["rows"]:
            if (row["runtime_e4m3_bytes_changed"]==0 and row["combined_alpha_bit_errors"]==0
                    and row["wins"]>=.8*len(row["raw_ms"]) and row["vector_p50"]<=.95*row["raw_p50"]):
                self.vector_shapes.add((row["m"],row["k"]))
        return sorted(self.vector_shapes)

    def register_tiles(self, report, libraries):
        """Use a paired isolated measurement to nominate a tile for whole-query validation."""
        if self.started:
            raise RuntimeError("Choose GEMM kernels before capturing a graph")
        if report["device"] != torch.cuda.get_device_name(self.device):
            raise ValueError("Tile measurements came from a different GPU")
        chosen = {}
        for row in report["shapes"]:
            shape = tuple(row["shape_mnk"])
            baseline = row["variants"]["v7"]["samples_ms"]
            candidates = []
            for label, case in row["variants"].items():
                if label == "v7" or label not in libraries or case.get("all_widths_eligible") is False:
                    continue
                samples = case["samples_ms"]
                if len(samples) != len(baseline) or len(samples) < 8:
                    continue
                wins = sum(v < ref for v, ref in zip(samples,baseline))
                if (case["finite"] and case["max_abs_vs_v7"] == 0 and wins >= math.ceil(.8*len(samples))
                        and median(samples) <= .95*median(baseline)):
                    candidates.append((median(samples), label))
            if candidates:
                _, label = min(candidates)
                self.gemm_by_shape[shape] = _load(libraries[label], "cogact_qkvo_gemm",
                                                   [P]*3 + [I]*3 + [P, P, ct.c_size_t, P])
                chosen[shape] = label
        return chosen

    @torch.inference_mode()
    def prepare(self, words, scale, center, cache=False):
        if self.started:
            raise RuntimeError("Prepare all E4M3 banks before using the shared execution workspace")
        if words.ndim != 3 or words.shape[0] != 4 or words.dtype not in (torch.int32, torch.uint32):
            raise ValueError("Expected four packed QG128 planes of 32-bit words")
        _, n, kw = words.shape
        k = kw * 16
        if min(n, k) <= 0 or n % 16 or k % 128 or words.numel() > 2**31-1:
            raise ValueError(f"Unsupported GEMM dimensions {n} × {k}")
        if any(t.device != self.device or not t.is_contiguous() for t in (words, scale, center)):
            raise ValueError("Contiguous CUDA tensors on the engine device are required")
        if any(t.dtype != torch.bfloat16 or t.shape != (n, k//128) for t in (scale, center)):
            raise ValueError("Expected BF16 affine tensors of shape [N,K/128]")
        gains = torch.empty(4, device=self.device, dtype=torch.float32)
        stream = torch.cuda.current_stream(self.device).cuda_stream
        _call(self._gain, words.data_ptr(), scale.data_ptr(), center.data_ptr(), gains.data_ptr(), n*kw, stream)
        derived = tag = None
        if cache:
            derived = torch.empty(n*k, device=self.device, dtype=torch.uint8)
            tag = torch.zeros(1, device=self.device, dtype=torch.int32)
            self.cached_bytes += derived.nbytes + tag.nbytes
        elif self.weight.numel() < n*k:
            self.weight = torch.empty(n*k, device=self.device, dtype=torch.uint8)
        if self.activation.numel() < self.max_rows*k:
            self.activation = torch.empty(self.max_rows*k, device=self.device, dtype=torch.uint8)
        executed = torch.zeros(1, device=self.device, dtype=torch.int32)
        self.peak_gain_bytes += gains.nbytes
        return Bank(words, scale, center, gains, executed, derived, tag)

    @torch.inference_mode()
    def project(self, x, bank, selected_bits, bias=None, activation_producer=None):
        """A live CUDA int32 scalar stores 2/4/6/8. Returns BF16 with input leading dimensions."""
        n, k = bank.shape
        allowed=(torch.bfloat16,) if activation_producer is None else (torch.float32,torch.float16,torch.bfloat16)
        if (x.device != self.device or x.dtype not in allowed or x.shape[-1] != k
                or not x.is_contiguous()):
            raise ValueError("Expected contiguous BF16 activation with matching K on the engine device")
        rows = x.numel()//k
        if not 0 < rows <= self.max_rows:
            raise ValueError("Projection exceeds the prepared activation workspace")
        if selected_bits.dtype != torch.int32 or selected_bits.device != self.device or selected_bits.numel() != 1:
            raise ValueError("Selected width must be a CUDA int32 scalar")
        if bias is not None and (bias.shape != (n,) or bias.device != self.device or bias.dtype != torch.bfloat16):
            raise ValueError("Expected BF16 per-output bias on the engine device")
        self.started = True
        out = torch.empty((*x.shape[:-1], n), device=self.device, dtype=torch.bfloat16)
        stream = torch.cuda.current_stream(self.device).cuda_stream
        if activation_producer is None:
            quant = self._vector_quant if (rows,k) in self.vector_shapes and x.data_ptr()%16==0 else self._quant
            _call(quant,x.data_ptr(),self.activation.data_ptr(),self.peaks.data_ptr(),
                  self.alpha.data_ptr(),rows,k,1.0,0,stream)
        else:
            activation_producer(self.activation,self.peaks,self.alpha,stream)
        weight = self.weight if bank.cached is None else bank.cached
        previous = 0 if bank.previous is None else bank.previous.data_ptr()
        _call(self._encode, bank.words.data_ptr(), bank.scale.data_ptr(), bank.center.data_ptr(),
              bank.gains.data_ptr(), selected_bits.data_ptr(), previous, self.refresh.data_ptr(),
              weight.data_ptr(), self.alpha.data_ptr(), bank.executed_bits.data_ptr(), n*k//16, stream)
        gemm = self.gemm_by_shape.get((rows,n,k), self._gemm)
        _call(gemm, self.activation.data_ptr(), weight.data_ptr(), out.data_ptr(),
              rows, n, k, self.alpha.data_ptr(), self.workspace.data_ptr(), self.workspace.nbytes, stream)
        if bias is not None:
            out.add_(bias)
        return out

    def memory(self):
        temporary = (self.workspace, self.weight, self.activation, self.peaks, self.alpha, self.refresh)
        return {"four_scalar_gains_bytes": self.peak_gain_bytes, "last_width_cache_bytes": self.cached_bytes,
                "execution_receipt_bytes": self.peak_gain_bytes // 4,
                "shared_workspace_bytes": sum(t.nbytes for t in temporary)}
