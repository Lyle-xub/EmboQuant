"""Export digits observed while executing the pinned official fake quantizer.

No training, replacement quantizer or prefix routing is introduced here.
The caller supplies the effective (post-LET) temporary weight and LWC state.
"""
import ast
from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
from types import SimpleNamespace
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils._python_dispatch import TorchDispatchMode

REVISION = "e2f54d197b401b13f9c636a6b29e9ef3ac7720d5"
HASHES = {
    "quantize/quantizer.py": "4b757f5d6bb776f771629da8de7a8f906d1a3e407fa9138e874218203d0eeb0e",
    "quantize/int_moe.py": "28f3d47977c72243c6d96c7adfdcb54d4db344f4cbf3174b0d9c184b25fa84cd",
}

def official_classes(root=None):
    bundled_source = Path(__file__).resolve().with_name("_official_mobiquant")
    root = Path(root or os.getenv("MOBIQUANT_SOURCE", bundled_source))
    # Explicit source paths still require the same pinned byte-level verification.
    for name, expected in HASHES.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Unverified official source: {name}; expected revision {REVISION}")
    ns = dict(torch=torch, nn=nn, F=F, math=math, CLIPMIN=1e-5,
              args=SimpleNamespace(target_activation_ratio_eval=None, target_bit_eval=None, slice_bits_list=[2]*4))
    for file, names in [("quantize/quantizer.py", {"TruncPTQQuantizer"}),
                        ("quantize/int_moe.py", {"hard_gate", "GateMask", "QuantMoE"})]:
        tree = ast.parse((root / file).read_text(encoding="utf-8"))
        nodes = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names]
        exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), str(root / file), "exec"), ns)
    return ns

class _CaptureDigits(TorchDispatchMode):
    def __init__(self):
        self.digits = []
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if func == torch.ops.aten.clamp.default and len(args) >= 3 and args[1:3] == (0, 3):
            self.digits.append(out.detach().to(torch.uint8).clone())
        return out

@dataclass
class ExportedSlices:
    q: torch.Tensor
    scales: torch.Tensor
    offsets: torch.Tensor
    bias: torch.Tensor | None
    quant_group: int
    metadata: dict
    official_z0: torch.Tensor | None = None

    def dequantize(self):
        k = self.q.shape[-1]
        return (self.scales.repeat_interleave(self.quant_group, -1)[..., :k] * self.q.float()
                + self.offsets.repeat_interleave(self.quant_group, -1)[..., :k])

@torch.no_grad()
def export_official_layer(layer, *, checkpoint_ref=None):
    """Execute official buildq_routed and capture its clamp outputs, not guessed digits.

    Requires an evaluated official QuantMoE with calibrated scale/zero and effective
    temp_weight/temp_bias. Bias is folded E times to reproduce upstream's forward.
    This does not silently apply LET: its activation transform remains the caller's job.
    """
    if layer.training or not layer.use_temporary_parameter:
        raise ValueError("Expected eval QuantMoE with effective temporary parameters")
    cfg = layer.stage_config
    if cfg is None or cfg.get("stage_type") != "buildq_routed" or cfg.get("slice_bit_list") != [2]*4:
        raise ValueError("Only official buildq_routed [2,2,2,2] is supported")
    quant = layer.weight_quantizer
    w = layer.temp_weight
    if w.dtype != torch.float32 or quant.scale is None or quant.round_zero_point is None:
        raise ValueError("FP32 effective weight and calibrated scale/zero are required")
    if not quant.group_size or w.shape[1] % quant.group_size or quant.deficiency:
        raise ValueError("Official export currently requires full quantization groups; packed API supports tails")
    if layer.use_act_quant:
        raise ValueError("Activation quantization is outside the FP32 contract")
    capture = _CaptureDigits()
    with capture:
        layer(torch.zeros(1, 1, w.shape[1], dtype=w.dtype, device=w.device))
    if len(capture.digits) != 4:
        raise RuntimeError(f"Expected four official digit tensors, got {len(capture.digits)}")
    m, k = w.shape
    scales = torch.stack([quant.scale.reshape(m, -1) / (4**e) for e in range(4)])
    zeros = torch.stack([quant.round_zero_point.reshape(m, -1)] + [torch.full_like(scales[0], 2)]*3)
    bias = None if layer.temp_bias is None else (layer.temp_bias.detach() * 4).contiguous()
    return ExportedSlices(torch.stack([q.reshape(m, k) for q in capture.digits]).contiguous(),
                          scales.contiguous(), (scales * (.5-zeros)).contiguous(), bias, quant.group_size,
                          {"source_revision": REVISION, "source_hashes": HASHES,
                           "quantization_structure": "official_s0_z0_e4_qg128_v1" if quant.group_size==128 else None,
                           "checkpoint_ref": checkpoint_ref,
                           "integration_status": "INTEGRATION_NOT_TESTED" if checkpoint_ref is None else "EXPORTED_REQUIRES_ORACLE",
                           "effective_post_LET_weight_required": True,
                           "bias_fold": "official forward adds E*bias irrespective of routing; exported bias = 4*bias"},
                          zeros[0].detach().clone().contiguous())

def synthetic_official_layer(k=128, m=7, bias=False, seed=17):
    """Small artificial official layer for code-oracle tests, not a checkpoint."""
    torch.manual_seed(seed)
    ns = official_classes()
    layer = ns["QuantMoE"](nn.Linear(k, m, bias=bias),
        weight_quant_params=dict(n_bits=2, group_size=128, symmetric=False, lwc=True, dynamic_method="per_channel"),
        bit_list=[2]*4, disable_input_quant=True).eval()
    layer.temp_weight, layer.temp_bias = layer.weight.detach(), layer.bias
    layer.weight_quantizer(layer.temp_weight)
    layer.use_temporary_parameter = True
    layer.stage_config = dict(stage_type="buildq_routed", slice_bit_list=[2]*4)
    layer.Mask_Router.global_threshold = -float("inf")
    return layer
