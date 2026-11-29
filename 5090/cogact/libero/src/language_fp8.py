"""Fixed full-token E4M3 Llama projections within the exact-v8 CogACT host."""

from contextlib import ExitStack, contextmanager
import re

import torch
import triton
import triton.language as tl

from fp8_linear import FP8LlamaProjectionBank


LANGUAGE_PREFIX = "vlm.llm_backbone.llm.model.layers"
LAYER_COUNT = 32
VISUAL_TOKENS = 256
PROJECTED_MEMBERS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                     "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
_GROUP = re.compile(rf"{re.escape(LANGUAGE_PREFIX)}\.(\d+)")
_TARGET_MEMBERS = {f"{LANGUAGE_PREFIX}.{i}.{suffix}" for i in range(LAYER_COUNT) for suffix in PROJECTED_MEMBERS}


def is_fixed_language_group(name):
    match = _GROUP.fullmatch(name)
    return match is not None and 0 <= int(match[1]) < LAYER_COUNT


def is_replaced_language_bank(entry):
    members = tuple(entry["members"])
    matched = [member in _TARGET_MEMBERS for member in members]
    if any(matched) and not all(matched):
        raise ValueError(f"The West bank crosses the fixed Llama projection boundary: {members}")
    return bool(matched) and all(matched)


def partition_language_banks(entries):
    retained, replaced = [], []
    for entry in entries:
        (replaced if is_replaced_language_bank(entry) else retained).append(entry)
    members = [name for entry in replaced for name in entry["members"]]
    if len(members) != len(_TARGET_MEMBERS) or set(members) != _TARGET_MEMBERS:
        raise ValueError("The source route manifest did not cover exactly the seven dense projections of each Llama layer")
    return retained, replaced


@triton.jit
def cogact_fixed_language_begin(markers, rows):
    tl.store(markers, rows)


@triton.jit
def cogact_fixed_language_end(markers, rows):
    tl.store(markers + 1, rows)


class FixedLanguageFP8:
    """Reversibly install fixed FP8 onto a native, dense, 32-layer Llama instance."""

    def __init__(self, core, *, checkpoint_sha256):
        if not isinstance(checkpoint_sha256, str) or not re.fullmatch(r"[a-f0-9]{64}", checkpoint_sha256):
            raise ValueError("Pass the already verified upstream checkpoint SHA-256")
        self.decoder = core.vlm.llm_backbone.llm.model
        if (len(self.decoder.layers), self.decoder.config.hidden_size, self.decoder.config._attn_implementation) != (
                LAYER_COUNT, 4096, "sdpa"):
            raise ValueError("Expected CogACT's native 32-layer full-token causal SDPA Llama")
        self.source = checkpoint_sha256
        self.original_weights = tuple(
            (f"{LANGUAGE_PREFIX}.{i}.{suffix}", layer.get_submodule(suffix), layer.get_submodule(suffix).weight)
            for i, layer in enumerate(self.decoder.layers) for suffix in PROJECTED_MEMBERS
        )
        self.bank = FP8LlamaProjectionBank(self.decoder, scope="all", mode="fp8", scaling="tensor")
        if len(self.bank.groups) != 4 * LAYER_COUNT:
            raise ValueError("The fixed Llama bank must emit four physical GEMMs per layer")
        self.device = self.original_weights[0][2].device
        self.markers = torch.empty(2, dtype=torch.int32, device=self.device)
        self.last_proof = None

    @contextmanager
    def installed(self, *, expected_rows):
        """Install FP8 while qualifying/capturing the native causal prefill."""
        if type(expected_rows) is not int or expected_rows <= VISUAL_TOKENS:
            raise ValueError("Expected the complete native row count including all 256 visual and all text tokens")
        for name, module, parameter in self.original_weights:
            if module.weight is not parameter or parameter.numel() != module.in_features * module.out_features:
                raise ValueError(f"The fixed FP8 source lost its dense upstream weight: {name}")
        self.last_proof = None

        original_bound = self.decoder.forward
        had_forward = "forward" in self.decoder.__dict__
        original_instance = self.decoder.__dict__.get("forward")
        visits = []
        geometry = (1, expected_rows, 4096)

        def monitor(_module, args, kwargs, *, layer):
            hidden = args[0] if args else kwargs["hidden_states"]
            visits.append((layer, tuple(hidden.shape)))

        def forward(*args, **kwargs):
            value = kwargs.get("inputs_embeds")
            if (value is None or tuple(value.shape) != geometry or value.dtype != torch.bfloat16
                    or kwargs.get("use_cache") is not False or kwargs.get("attention_mask") is not None
                    or kwargs.get("position_ids") is not None):
                raise ValueError("The native fixed-FP8 prefill lost BF16 full rows, causality, or positions")
            visits.clear()
            cogact_fixed_language_begin[(1,)](self.markers, expected_rows, num_warps=1)
            result = original_bound(*args, **kwargs)
            cogact_fixed_language_end[(1,)](self.markers, expected_rows, num_warps=1)
            if visits != [(layer, geometry) for layer in range(LAYER_COUNT)]:
                raise RuntimeError(("A fixed-FP8 layer did not execute all native rows", visits))
            if tuple(result.last_hidden_state.shape) != geometry:
                raise RuntimeError("Fixed FP8 changed the native final hidden-state geometry")
            self.last_proof = dict(token_rows=expected_rows, visual_tokens=VISUAL_TOKENS,
                                   prompt_tokens=expected_rows - VISUAL_TOKENS,
                                   layer_token_rows=[shape[1] for _, shape in visits],
                                   device_region_markers=["cogact_fixed_language_begin", "cogact_fixed_language_end"])
            return result

        with self.bank.installed(), ExitStack() as hooks:
            for index, layer in enumerate(self.decoder.layers):
                def check(_module, args, kwargs, *, number=index):
                    monitor(_module, args, kwargs, layer=number)
                hooks.callback(layer.register_forward_pre_hook(check, with_kwargs=True).remove)
            self.decoder.forward = forward
            try:
                yield self
            finally:
                if had_forward:
                    self.decoder.forward = original_instance
                else:
                    del self.decoder.forward

    def proof(self):
        if self.last_proof is None:
            raise ValueError("No actual full-token fixed language prefill has executed")
        return self.last_proof

    def metadata(self):
        return {**self.bank.metadata(), "source_checkpoint_sha256": self.source,
                "source_weight_dtype": "BF16", "source_native_parameters_retained": True,
                "logical_projection_count": len(self.original_weights), "language_layers": LAYER_COUNT,
                "physical_fp8_gemm_count": 4 * LAYER_COUNT, "routed_language_groups": 0,
                "expected_visual_tokens": VISUAL_TOKENS, "sdpa": "native causal"}
