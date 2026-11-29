"""Optional full-token dense CogACT projections for CUDA Graph capture."""

from contextlib import ExitStack, contextmanager

import torch
from torch.nn import functional as F


_FP8_MAX = 448.0
_ABSENT = object()


def fp8_packet(tensor, *, rowwise=False):
    """Quantize BF16 input to finite E4M3 with its FP32 dequantization scale."""
    if tensor.ndim != 2 or tensor.dtype != torch.bfloat16:
        raise ValueError("E4M3 packing expects a BF16 matrix")
    value = tensor.float()
    peak = value.abs().amax(1, keepdim=True) if rowwise else value.abs().amax()
    scale = (peak / _FP8_MAX).clamp_min_(1.e-12)
    return (value / scale).clamp_(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn), scale


class _ProjectionGroup:
    def __init__(self, name, modules, mode, rowwise, fast_accum, *, vision=False):
        self.name, self.modules, self.mode = name, modules, mode
        self.rowwise, self.fast_accum = rowwise, fast_accum
        self.vision = vision
        self.k = modules[0].in_features
        self.sizes = tuple(module.out_features for module in modules)
        device = modules[0].weight.device
        if any(not isinstance(module, torch.nn.Linear)
               or module.in_features != self.k or tuple(module.weight.shape) != (module.out_features, self.k)
               or module.weight.device != device or not module.weight.is_cuda or module.weight.dtype != torch.bfloat16
               for module in modules):
            raise ValueError(f"Expected same-device dense BF16 original weights for {name}")
        self.bias = None
        if any(module.bias is not None for module in modules):
            bias = modules[0].bias
            if (not vision or len(modules) != 1 or bias.dtype != torch.bfloat16
                    or bias.device != device or tuple(bias.shape) != self.sizes):
                raise ValueError(f"Unexpected bias layout for {name}")
            self.bias = bias.detach().contiguous()
        source = (modules[0].weight.detach() if len(modules) == 1
                  else torch.cat([module.weight.detach() for module in modules], dim=0))
        if mode == "fp8":
            if self.k % 16 or sum(self.sizes) % 16:
                raise ValueError(f"Unexpected FP8 GEMM alignment for {name}")
            values, gain = fp8_packet(source.contiguous(), rowwise=rowwise)
            self.weights = values.T
            self.gain = gain.T.contiguous() if rowwise else gain
        else:
            self.weights = source
            self.gain = None
        self.clear()

    def clear(self):
        self.input = None
        self.outputs = None
        self.used = set()

    def _run(self, value):
        if (self.vision and value.dtype == torch.float32 and torch.is_autocast_enabled("cuda")
                and torch.get_autocast_dtype("cuda") == torch.bfloat16):
            # Native CUDA linear autocast narrows FP32 LayerNorm/residual
            # streams to BF16 before consuming the projection weights.
            value = value.to(torch.bfloat16)
        if value.dtype != torch.bfloat16 or value.shape[-1] != self.k or value.device != self.weights.device:
            raise ValueError(f"Unexpected dense BF16 activation at {self.name}")
        if self.mode == "bf16-fused":
            return F.linear(value, self.weights)
        flat = value.reshape(-1, self.k).contiguous()
        activation, scale = fp8_packet(flat, rowwise=self.rowwise)
        output = torch._scaled_mm(activation, self.weights, scale, self.gain, bias=self.bias, out_dtype=torch.bfloat16,
                                  use_fast_accum=self.fast_accum)
        return output.reshape(*value.shape[:-1], -1)

    def forward_for(self, member):
        if len(self.modules) == 1:
            return self._run

        def run(value):
            if self.input is not value or member in self.used:
                if self.outputs is not None:
                    raise RuntimeError(f"The native sibling projection order changed at {self.name}")
                self.input = value
                self.outputs = self._run(value).split(self.sizes, dim=-1)
            output = self.outputs[member]
            self.used.add(member)
            if len(self.used) == len(self.modules):
                self.clear()
            return output

        return run


class _ProjectionBank:
    @contextmanager
    def installed(self):
        """Install only during eager qualification or capture, then restore the instance."""
        if self.active:
            raise RuntimeError("This projection bank is already installed")
        self.active = True
        previous = []
        try:
            for group in self.groups:
                for i, module in enumerate(group.modules):
                    previous.append((module, module.__dict__.get("forward", _ABSENT)))
                    module.forward = group.forward_for(i)
            yield self
            if any(group.outputs is not None for group in self.groups):
                raise RuntimeError("A projection group did not consume all its outputs")
        finally:
            for module, original in reversed(previous):
                if original is _ABSENT:
                    del module.forward
                else:
                    module.forward = original
            for group in self.groups:
                group.clear()
            self.active = False

    def metadata(self):
        allocations = sum(group.weights.nbytes + (0 if group.gain is None else group.gain.nbytes) for group in self.groups)
        return dict(scope=self.scope, mode=self.mode, scale_granularity=self.scaling if self.mode == "fp8" else None,
                    activation_operand="E4M3" if self.mode == "fp8" else "BF16",
                    weight_operand="E4M3" if self.mode == "fp8" else "BF16", output_dtype="BF16",
                    fast_accum=self.fast_accum if self.mode == "fp8" else None,
                    gemm_api="torch._scaled_mm" if self.mode == "fp8" else "torch.nn.functional.linear",
                    additional_resident_bytes=allocations,
                    groups=[dict(name=group.name, k=group.k, n=sum(group.sizes), fused_parts=list(group.sizes))
                            for group in self.groups])


class FP8LlamaProjectionBank(_ProjectionBank):
    """Prepare an independent packed bank and reversibly patch projection forwards."""

    @torch.inference_mode()
    def __init__(self, llama_decoder, scope="mlp", mode="fp8", *, scaling="tensor", fast_accum=True):
        if scope not in ("mlp", "all") or mode not in ("fp8", "bf16-fused") or scaling not in ("tensor", "row"):
            raise ValueError("Unsupported CogACT Llama projection experiment")
        if llama_decoder.training or getattr(llama_decoder.config, "pretraining_tp", 1) != 1:
            raise ValueError("Expected the original eval-mode dense Llama projection entry")
        self.scope, self.mode, self.scaling = scope, mode, scaling
        self.fast_accum = bool(fast_accum)
        self.groups = []
        self.active = False
        for i, layer in enumerate(llama_decoder.layers):
            parts = {"mlp.gate_up": (layer.mlp.gate_proj, layer.mlp.up_proj)}
            if mode == "fp8":
                parts["mlp.down_proj"] = (layer.mlp.down_proj,)
            if scope == "all":
                attn = layer.self_attn
                parts["self_attn.qkv"] = (attn.q_proj, attn.k_proj, attn.v_proj)
                if mode == "fp8":
                    parts["self_attn.o_proj"] = (attn.o_proj,)
            self.groups.extend(_ProjectionGroup(f"layers.{i}.{name}", modules, mode, scaling == "row", self.fast_accum)
                               for name, modules in parts.items())


class FP8VisionProjectionBank(_ProjectionBank):
    """Use FP8 for the original DINO and SigLIP block linear projections."""

    @torch.inference_mode()
    def __init__(self, vision_backbone, scope="mlp", *, scaling="tensor", fast_accum=True):
        if scope not in ("mlp", "all") or scaling not in ("tensor", "row"):
            raise ValueError("Unsupported CogACT vision projection experiment")
        if vision_backbone.training:
            raise ValueError("Expected original eval-mode DINO and SigLIP")
        self.scope, self.mode, self.scaling = scope, "fp8", scaling
        self.fast_accum = bool(fast_accum)
        self.groups = []
        self.active = False
        for name in ("dino_featurizer", "siglip_featurizer"):
            blocks = getattr(vision_backbone, name).blocks
            for i, block in enumerate(blocks):
                parts = {"mlp.fc1": block.mlp.fc1, "mlp.fc2": block.mlp.fc2}
                if scope == "all":
                    parts.update({"attn.qkv": block.attn.qkv, "attn.proj": block.attn.proj})
                self.groups.extend(_ProjectionGroup(f"{name}.blocks.{i}.{key}", (module,), self.mode,
                                                    scaling == "row", self.fast_accum, vision=True)
                                   for key, module in parts.items())

    def metadata(self):
        result = super().metadata()
        for row, group in zip(result["groups"], self.groups, strict=True):
            row["bias"] = "native BF16 GEMM epilogue" if group.bias is not None else None
        return result


@contextmanager
def install_projection_banks(*banks):
    """Bind several disjoint banks inside one graph warmup/capture context."""
    with ExitStack() as stack:
        yield tuple(stack.enter_context(bank.installed()) for bank in banks)
