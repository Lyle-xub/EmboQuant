"""Fuse O/Down residual and the next row-scaled AdaRMSNorm in fixed W4A4."""

import ctypes as ct
import json

import torch

from pi05_sbq_opt_v2 import patch_method
from pi05_w4a4_chain import ATTN_OUT, DOWN, GEGLU, O, QKV, SCALES, Chain, full


BASELINE = "chain-baseline"
FUSED_O = "fused-o"
FUSED_DOWN = "fused-down"
FUSED_BOTH = "fused-o-down"
ARMS = (BASELINE, FUSED_O, FUSED_DOWN, FUSED_BOTH)
FUSIONS = {BASELINE: (), FUSED_O: (ATTN_OUT,), FUSED_DOWN: (DOWN,), FUSED_BOTH: (ATTN_OUT, DOWN)}


def patch_final_norm(pipe):
    def rewrite(source):
        anchor = "fvk.ada_rms_norm_style("
        if source.count(anchor) != 1:
            raise ValueError("Unexpected final AdaRMSNorm dispatch")
        return source.replace(anchor, "self._w4a4_bank.residual_norm.final_norm(")

    patch_method(pipe, "transformer_decoder", rewrite)


class ResidualChain(Chain):
    def __init__(self, bank, native):
        super().__init__(bank, native)
        path = native.with_name("libpi05_w4a4_residual_norm.so")
        self.fused = ct.CDLL(str(path)).pi05_w4_residual_norm
        self.fused.argtypes = [ct.c_void_p]*10 + [ct.c_int, ct.c_float, ct.c_void_p]
        self.arm, self.pending = BASELINE, None
        bank.residual_norm = self
        self.config.update(chain={arm: [QKV, O, GEGLU] for arm in ARMS},
                           residual_norm={arm: list(kinds) for arm, kinds in FUSIONS.items()},
                           residual_norm_sha256=full.sbq.file_sha(path))

    def enabled(self, option):
        return option in (QKV, O, GEGLU)

    def calibrate(self, args, runtime, data, signature):
        prior = args.run.parent / "20261128-pi05-w4a4-chain/arms/pi05/paired-v1"
        frozen = prior / "calibration-scales.json"
        proof = json.loads(frozen.read_text(encoding="utf-8"))
        cfg = json.loads((prior/"actual-config.json").read_text(encoding="utf-8"))
        fields = ("calibration_sha256", "calibration_noise_seed", "calibration_divisor", "chain_sha256")
        if any(proof[k] != cfg[k] for k in fields) or self.config["chain_sha256"] != cfg["chain_sha256"]:
            raise ValueError("Frozen calibration or prior decoder consumer binary differs")
        self.scales = torch.tensor([proof["scale_by_site"][name] for name in SCALES],
                                   device="cuda", dtype=torch.float32)
        if self.scales.shape != (2, 10, 18) or not torch.isfinite(self.scales).all() or not (self.scales > 0).all():
            raise ValueError("Invalid frozen O/Down calibration")
        self.config.update({k: proof[k] for k in fields}, frozen_scale_table_sha256=full.sbq.file_sha(frozen))
        (args.out / "calibration-scales.json").write_bytes(frozen.read_bytes())
        full.sbq.save(args.out / "kernel-checks.json", self.check_kernels(runtime.stream.cuda_stream))

    def defer_residual(self, name, layer, x, gate, rows, n, splits, a, scalar, w):
        if name not in FUSIONS[self.arm]:
            return False
        if self.pending is not None or not scalar or (rows, n) != (10, 1024) or not 0 <= layer < 18:
            raise ValueError("Unexpected residual producer")
        step = self.bank.pipe._fp8_current_decoder_step
        self.pending = name, layer, step, x, gate, a, w, splits
        return True

    def consume(self, x, weight, style, gate, rows, width, eps, stream):
        name, layer, step, residual, old_gate, a, w, splits = self.pending
        bank, pipe = self.bank, self.bank.pipe
        if name == ATTN_OUT:
            expected_style = pipe._style_slice_ptr("decoder_style_ffn", step, layer)
        elif layer < 17:
            expected_style = pipe._style_slice_ptr("decoder_style_attn", step, layer + 1)
        else:
            expected_style = pipe._style_slice_ptr("decoder_style_final", step)
        if (rows, width) != (10, 1024) or (x, gate, style) != (residual, old_gate, expected_style):
            raise ValueError("Residual producer did not match its next AdaRMSNorm")
        bank.call(self.fused, bank.parts.data_ptr(), a, w, x, gate, weight, style, bank.q.data_ptr(), bank.sf.data_ptr(),
                  bank.scales[0].data_ptr(), splits, eps, stream)
        self.pending = None

    def final_norm(self, x, weight, style, out, gate, rows, width, eps, stream):
        if self.pending is not None:
            self.bank.norm(x, weight, style, out, gate, rows, width, eps, stream)
        else:
            self.bank.fvk.ada_rms_norm_style(x, weight, style, out, gate, rows, width, eps, stream=stream)

    def check_kernels(self, stream):
        bank = self.bank
        generator = torch.Generator(device="cuda").manual_seed(0x05A4)
        rows, width = 10, 1024
        opts = dict(device="cuda", dtype=torch.bfloat16, generator=generator)
        results = []
        for splits, final in ((8, False), (4, False), (4, True)):
            x, gate = (torch.randn((rows, width), **opts) for _ in range(2))
            test_x, test_gate = x.clone(), gate.clone()
            weight = torch.randn(width, **opts)
            style = torch.randn((rows, 3*width), **opts)
            partial = torch.randn((splits, rows, width), device="cuda", generator=generator)
            a, w = (torch.tensor([v], dtype=torch.float32, device="cuda") for v in (0.03125, 0.25))
            pointers = [t.data_ptr() for t in (partial, a, w)]
            q, sf, scale = bank.q.data_ptr(), bank.sf.data_ptr(), bank.scales[0].data_ptr()
            bank.call(self.lib.pi05_chain_residual, *pointers, x.data_ptr(), gate.data_ptr(), rows*width, splits, stream)
            if final:
                normed = torch.empty_like(x)
                bank.fvk.ada_rms_norm_style(x.data_ptr(), weight.data_ptr(), style.data_ptr(), normed.data_ptr(),
                                            gate.data_ptr(), rows, width, 1.e-6, stream=stream)
                bank.call(bank.raw.ae_tiered_pack, normed.data_ptr(), q, sf, scale, rows, width, 4, 0, stream)
            else:
                bank.call(bank.bridge.pi05_w4_norm_pack, x.data_ptr(), weight.data_ptr(), style.data_ptr(), gate.data_ptr(),
                          q, sf, scale, rows, width, 1.e-6, stream)
            activation = (bank.q.flatten()[:rows*width//2], bank.sf.flatten()[:rows*width//16], bank.scales[0])
            reference = [t.clone() for t in (*activation, x, gate)]
            bank.call(self.fused, *pointers, test_x.data_ptr(), test_gate.data_ptr(), weight.data_ptr(), style.data_ptr(),
                      q, sf, scale, splits, 1.e-6, stream)
            differences = [int((ref != test).sum()) for ref, test in zip(reference, (*activation, test_x, test_gate), strict=True)]
            if any(differences):
                raise ValueError(f"Fused {splits}-split residual norm disagrees with the incumbent, {final=}: {differences}")
            results.append(dict(splits=splits, final=final, output_byte_differences=differences))
        return results
