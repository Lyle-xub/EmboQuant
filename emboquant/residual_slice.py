"""Inference-only linear modules backed by a single QG128 bank per projection."""

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from ._ops import gemm_into, prepare_gemm
from .config import ComputeConfig, ThorTuningConfig
from .producer import Producer, prepare_producer, produce_into
from .slice_bank import (
    SingleSliceBank,
    load_fused_weights,
    load_weight,
    pack_weight,
    pack_weights,
    resolve_weight_file,
)
from .tuner import KernelChoice, default_tuner

_CHECKPOINT_BIAS = object()


def _checkpoint_features(references, bias):
    from safetensors import safe_open

    widths, pieces = [], []
    for path, key in references:
        with safe_open(str(resolve_weight_file(path, key)), framework="pt", device="cpu") as shard:
            shape = shard.get_slice(key).get_shape()
            if len(shape) != 2:
                raise ValueError(f"{key} must be a projection matrix")
            widths.append(shape[0])
            bias_key = key.removesuffix("weight") + "bias"
            if bias is _CHECKPOINT_BIAS:
                names = set(shard.keys())
                value = (
                    shard.get_tensor(bias_key)
                    if key.endswith("weight") and bias_key in names
                    else None
                )
                if (
                    value is None
                    and key.endswith("weight")
                    and (Path(path).is_dir() or Path(path).suffix == ".json")
                ):
                    try:
                        other = resolve_weight_file(path, bias_key)
                    except KeyError:
                        other = None
                    if other is not None:
                        with safe_open(str(other), framework="pt", device="cpu") as bias_shard:
                            if bias_key in set(bias_shard.keys()):
                                value = bias_shard.get_tensor(bias_key)
                if value is not None and value.shape != (shape[0],):
                    raise ValueError(f"invalid checkpoint vector {bias_key}")
                pieces.append(value)
    if bias is _CHECKPOINT_BIAS:
        bias = (
            torch.cat(
                [
                    v.to(torch.bfloat16) if v is not None else torch.zeros(w, dtype=torch.bfloat16)
                    for w, v in zip(widths, pieces, strict=True)
                ]
            )
            if any(v is not None for v in pieces)
            else None
        )
    return widths, bias


def _fused_bias(linears):
    if all(layer.bias is None for layer in linears):
        return None
    return torch.cat(
        [
            layer.bias.detach().to("cpu", torch.bfloat16)
            if layer.bias is not None
            else torch.zeros(layer.out_features, dtype=torch.bfloat16)
            for layer in linears
        ]
    )


@dataclass(frozen=True)
class LinearPlan:
    gemm: object
    producer: Producer | None
    output: object
    before_gemm: object = None

    def run(self):
        if self.producer is not None:
            produce_into(self.producer)
        if self.before_gemm is not None:
            self.before_gemm()
        return self.run_gemm()

    def run_gemm(self):
        gemm_into(self.gemm)
        return self.output


class ResidualSliceLinear(nn.Module):
    """Use prepare(...).run in a graph. A Producer argument consumes already packed A."""

    def __init__(self, bank, bias=None):
        super().__init__()
        self.in_features, self.out_features = bank.k, bank.n
        self.hadamard_block = getattr(bank, "hadamard_block", 0)
        for name in ("planes", "scales", "neg_sz", "palette"):
            self.register_buffer(name, getattr(bank, name))
        if bias is not None:
            if bias.shape != (bank.n,):
                raise ValueError("bias width differs from the packed output width")
            bias = bias.detach().to(bank.planes.device, torch.bfloat16).contiguous()
        self.register_buffer("bias", bias)

    def _apply(self, fn, recurse=True):
        # Cast/move requests on parent modules must preserve the physical encoding.
        target = fn(self.planes.new_empty(0))
        if target.device != self.planes.device:
            return super()._apply(lambda t: t.to(device=target.device), recurse=recurse)
        if recurse:
            for child in self.children():
                child._apply(fn)
        return self

    @property
    def bank(self):
        return SingleSliceBank(
            self.out_features, self.in_features, self.planes, self.scales, self.neg_sz, self.palette,
            hadamard_block=self.hadamard_block,
        )

    @classmethod
    def from_cpu(cls, linear, *, device="cuda", **kwargs):
        return cls(pack_weight(linear.weight.detach(), device=device, **kwargs), linear.bias)

    @classmethod
    def from_checkpoint(cls, path, key, *, bias=_CHECKPOINT_BIAS, **options):
        _, bias = _checkpoint_features(((path, key),), bias)
        return cls(load_weight(path, key, **options), bias=bias)

    def prepare(
        self,
        x,
        *,
        mode="identity",
        producer_options=None,
        compute=None,
        tuning=None,
        tuner=None,
        out=None,
        residual=None,
        round_residual=False,
        output_rows=None,
        route=None,
        arena=None,
        workspace=None,
    ):
        compute = ComputeConfig() if compute is None else compute
        tuning = ThorTuningConfig() if tuning is None else tuning
        tuner = tuner or default_tuner()
        bank = self.bank
        bias = self.bias
        if output_rows is not None:
            start, stop = output_rows
            bank = bank.output_rows(start, stop)
            if bias is not None:
                bias = bias[start:stop]
        out_features = bank.n
        packed = isinstance(x, Producer)
        values = x.x if packed else x
        if values.ndim < 1 or values.shape[-1] != self.in_features:
            raise ValueError("input width differs from the bank")
        rows = values.numel() // self.in_features
        target_shape = (*values.shape[:-1], out_features)
        plan_producer = None
        if packed:
            if mode != "identity" or producer_options:
                raise ValueError("configure an existing producer at preparation time")
            if getattr(x, "hadamard_block", 0) != self.hadamard_block:
                raise ValueError("existing producer hadamard_block differs from the bank")
            producer = x
        else:
            choice = (
                tuner.choose(
                    (rows, out_features, self.in_features),
                    activation=compute.activation,
                    default_group=tuning.cta_group,
                )
                if compute.engine == "auto"
                else KernelChoice(compute.engine, tuning.cta_group)
            )
            opts = {"hadamard_block": self.hadamard_block} | choice.producer_options() | (producer_options or {})
            producer = prepare_producer(
                values.view(rows, self.in_features), mode, arena=arena, **opts
            )
            compute, tuning = (
                ComputeConfig(choice.engine, compute.activation),
                ThorTuningConfig(choice.cta_group),
            )
            plan_producer = producer

        def matrix(t):
            if t is None:
                return None
            if t.shape != target_shape:
                raise ValueError("residual/output shape must match the linear result")
            return t.view(rows, out_features)

        gemm = prepare_gemm(
            producer,
            bank,
            route=route,
            bias=bias,
            residual=matrix(residual),
            round_residual=round_residual,
            out=matrix(out),
            compute=compute,
            tuning=tuning,
            tuner=tuner,
            arena=arena,
            workspace=workspace,
        )
        return LinearPlan(gemm, plan_producer, gemm.out.view(target_shape))

    def forward(self, x, **kwargs):
        return self.prepare(x, **kwargs).run()


class FusedSplitLinear(ResidualSliceLinear):
    """Split one streamed projection into zero-copy views of its output rows."""

    num_branches = None

    def __init__(self, bank, widths, bias=None):
        super().__init__(bank, bias)
        self.widths = tuple(widths)
        if (len(self.widths) != self.num_branches or min(self.widths) <= 0
                or sum(self.widths) != bank.n):
            raise ValueError("split widths must partition the output features")

    @classmethod
    def from_cpu(cls, linears, **options):
        linears = tuple(linears)
        if len(linears) != cls.num_branches:
            raise ValueError(f"supply {cls.num_branches} projections in split order")
        return cls(
            pack_weights([l.weight.detach() for l in linears], **options),
            [l.out_features for l in linears],
            _fused_bias(linears),
        )

    @classmethod
    def from_checkpoints(cls, references, *, widths=None, bias=_CHECKPOINT_BIAS, **options):
        references = tuple(references)
        actual, bias = _checkpoint_features(references, bias)
        if len(actual) != cls.num_branches or (widths is not None and tuple(widths) != tuple(actual)):
            raise ValueError("split widths must match the checkpoint tensors")
        return cls(load_fused_weights(references, **options), actual, bias)

    def prepare(self, x, **kwargs):
        plan = super().prepare(x, **kwargs)
        if kwargs.get("output_rows") is not None:
            return plan
        return LinearPlan(plan.gemm, plan.producer, plan.output.split(self.widths, dim=-1))


class FusedQKVSliceLinear(FusedSplitLinear):
    """Q, K and V, including asymmetric GQA."""

    num_branches = 3


class FusedKVSliceLinear(FusedSplitLinear):
    """Cross-attention K and V share one bank and one activation producer."""

    num_branches = 2


@dataclass(frozen=True)
class FeedForwardPlan:
    gate_up: LinearPlan
    activation: Producer
    down: LinearPlan

    def produce_activation(self):
        if self.gate_up.gemm.gate_output is None:
            produce_into(self.activation)

    def run(self):
        self.gate_up.run()
        self.produce_activation()
        return self.down.run()


def prepare_interleaved_gate(operand, bank, activation, *, bias=None, arena=None, down_options=None,
                             engine="gate_up_e0m3"):
    rows, h = operand.x.shape[0], bank.n // 2
    # The down GEMM only needs the logical shape and the packed A buffers.
    logical = operand.x.as_strided((rows, h), (0, 0))
    summaries = (2 * min(10, h // 128) if engine == "persistent_gate_up_e0m3"
                 else 2 * ((rows + 255) // 256) * (h // 128))
    output = prepare_producer(logical, fp4=True, fp4_sums=True, fp8=False, arena=arena,
                              _gate_tile_summaries=summaries,
                              **(down_options or {}))
    output._args.mode = {"swiglu": 5, "geglu_tanh": 7}[activation]
    return prepare_gemm(operand, bank, bias=bias, compute=ComputeConfig(engine),
                        tuning=ThorTuningConfig(2), gate_output=output, arena=arena)


class FusedGateUpSliceLinear(ResidualSliceLinear):
    """One gate/up GEMM followed by a fused gated activation, quantizer and down router."""

    def __init__(self, bank, down, *, activation="swiglu", bias=None, interleave_gate_up=False):
        super().__init__(bank, bias)
        if type(down) is not ResidualSliceLinear:
            raise TypeError("down must be a packed ResidualSliceLinear")
        if activation not in ("geglu", "geglu_tanh", "swiglu") or bank.n != 2 * down.in_features:
            raise ValueError("gate/up must have two equal branches matching the down projection")
        if interleave_gate_up and (down.in_features % 128 or bank.k > 4096
                                   or activation not in ("geglu_tanh", "swiglu")
                                   or down.hadamard_block not in (0, 16)):
            raise ValueError("gate epilogue requires K <= 4096, complete output groups, hadamard_block in {0,16}, and SwiGLU or tanh GeGLU")
        self.interleave_gate_up = interleave_gate_up
        self.down = down
        self.activation = activation

    @classmethod
    def from_cpu(cls, linears, down, *, activation="swiglu", interleave_gate_up=False, **options):
        if isinstance(down, nn.Linear):
            down = ResidualSliceLinear.from_cpu(down, **options)
        linears = tuple(linears)
        if len(linears) != 2 or any(l.out_features != down.in_features for l in linears):
            raise ValueError("gate/up widths must match down.in_features")
        return cls(
            pack_weights([l.weight.detach() for l in linears], interleave_gate_up=interleave_gate_up, **options),
            down,
            interleave_gate_up=interleave_gate_up,
            activation=activation,
            bias=_fused_bias(linears),
        )

    @classmethod
    def from_checkpoints(
        cls, references, down, *, activation="swiglu", bias=_CHECKPOINT_BIAS, interleave_gate_up=False, **options
    ):
        references = tuple(references)
        widths, bias = _checkpoint_features(references, bias)
        if widths != [down.in_features, down.in_features]:
            raise ValueError("gate and up widths must both match down.in_features")
        return cls(
            load_fused_weights(references, interleave_gate_up=interleave_gate_up, **options),
            down, activation=activation, bias=bias, interleave_gate_up=interleave_gate_up
        )

    def _prepare_interleaved(self, x, *, down_options, down_compute, down_residual, down_out, round_residual,
                             tuner, arena, mode="identity", producer_options=None):
        packed = isinstance(x, Producer)
        values = x.x if packed else x
        rows = values.numel() // self.in_features
        if values.shape[-1] != self.in_features or (packed and (mode != "identity" or producer_options)):
            raise ValueError("invalid input to interleaved gate/up")
        options = dict(fp4=True, fp4_sums=True, fp8=False, hadamard_block=self.hadamard_block) | (producer_options or {})
        if packed and getattr(x, "hadamard_block", 0) != self.hadamard_block:
            raise ValueError("existing producer hadamard_block differs from the gate/up bank")
        operand = x if packed else prepare_producer(values.view(rows, self.in_features), mode, arena=arena, **options)
        key = f"{rows}x{self.bank.n}x{self.in_features}"
        engine = tuner.gate_up_engines.get(key, "gate_up_e0m3") if tuner is not None else "gate_up_e0m3"
        down_opts = dict(hadamard_block=self.down.hadamard_block) | (down_options or {})
        gate = prepare_interleaved_gate(operand, self.bank, self.activation, bias=self.bias, arena=arena,
                                        down_options=down_opts, engine=engine)
        activation = gate.gate_output
        first = LinearPlan(gate, None if packed else operand, activation)
        down = self.down.prepare(activation, compute=down_compute, tuner=tuner, arena=arena,
                                 residual=down_residual, out=down_out, round_residual=round_residual)
        result = down.output.view(*values.shape[:-1], self.down.out_features)
        return FeedForwardPlan(first, activation, LinearPlan(down.gemm, None, result))

    def prepare(self, x, *, down_options=None, down_compute=None, down_residual=None, down_out=None, round_residual=False,
                tuner=None, arena=None, **kwargs):
        values = x.x if isinstance(x, Producer) else x
        rows = values.numel() // self.in_features
        if self.interleave_gate_up and rows >= 64:
            return self._prepare_interleaved(x, down_options=down_options, down_compute=down_compute,
                                              down_residual=down_residual, down_out=down_out,
                                              round_residual=round_residual, tuner=tuner, arena=arena, **kwargs)
        first = super().prepare(x, arena=arena, tuner=tuner, **kwargs)
        h = self.down.in_features
        tuner = tuner or default_tuner()
        requested = down_compute or ComputeConfig()
        choice = (
            tuner.choose(
                (rows, self.down.out_features, h), activation=requested.activation
            )
            if requested.engine == "auto"
            else KernelChoice(requested.engine)
        )
        if self.interleave_gate_up:
            gate = first.gemm.out[:, :h]
            up = None
            act_mode = f"{self.activation}_interleaved"
        else:
            gate, up = first.gemm.out.split(h, dim=-1)
            act_mode = self.activation
        down_opts = dict(hadamard_block=self.down.hadamard_block) | (down_options or {})
        p = prepare_producer(
            gate,
            act_mode,
            aux=up,
            arena=arena,
            **(choice.producer_options() | down_opts),
        )
        down = self.down.prepare(
            p,
            compute=ComputeConfig(choice.engine, requested.activation),
            tuning=ThorTuningConfig(choice.cta_group),
            arena=arena,
            residual=down_residual,
            round_residual=round_residual,
            out=down_out,
        )
        result = down.output.view(*first.output.shape[:-1], self.down.out_features)
        return FeedForwardPlan(first, p, LinearPlan(down.gemm, None, result))
