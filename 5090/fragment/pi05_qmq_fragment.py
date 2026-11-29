"""π0.5 BF16 Fragment replacements on the two-band QMQ execution graph."""

import ctypes as ct
import json
import os
from pathlib import Path

import torch

from pi05_direct_a16 import DirectA16Bank
from pi05_qg128_gate_band import BandBank
from qmq_fragment import FragmentProjection


SPLIT = {
    "encoder_ffn_gate_up_w": ("encoder_ffn_gate_w", "encoder_ffn_up_w"),
    "decoder_ffn_gate_up_w": ("decoder_ffn_gate_w", "decoder_ffn_up_w"),
}
BOUNDARIES = {
    "vision_patch_embedding_w": (1152, 1152),
    "encoder_multi_modal_projector_w": (1152, 2048),
    "decoder_action_out_proj_w": (1024, 64),
}
STYLE = frozenset(("decoder_time_mlp_in_w", "decoder_time_mlp_out_w", "decoder_pre_attn_norm_mod_w",
                   "decoder_pre_ffn_norm_mod_w", "decoder_final_norm_mod_w"))


class QMQFragmentBank(DirectA16Bank):
    def __init__(self, *args, **kwargs):
        BandBank.__init__(self, *args, **kwargs)
        rows = json.loads(Path(os.environ["PI05_HISTORICAL_AUDIT"]).read_bytes())
        self.fragment_images = {}
        for row in rows:
            if row["backend"] != "flashrt_driver_fragment_sm120" or row["bits"] not in (2, 4):
                continue
            key = row["name"], row["bits"]
            value = (row["cubin_sha256"], row.get("physical_k", row["K"]), row.get("physical_n", row["M"]),
                     row.get("source_rows", row.get("T")))
            if self.fragment_images.setdefault(key, value) != value:
                raise ValueError(f"Historical projection image changed within the same route {key}")
        self.direct_a16_scope = "disabled"
        self.direct_capture_receipts = None
        self.fragment_packets = {}
        self.fragment_scratch = {}
        self.fragment_merge = {}
        self.style_fragment = False
        self.pending_fragment_residual = None
        self.pai = None
        if path := os.environ.get("QMQ_PI05_PAI_LIBRARY"):
            self.pai = ct.CDLL(path).qmq_pai_bf16_gate_norm
            self.pai.argtypes = [ct.c_void_p] * 7 + [ct.c_int, ct.c_float, ct.c_void_p]
            self.pai.restype = ct.c_int

    def _switch_direct(self, name, bits):
        if self.direct_a16_scope == "disabled" or bits > 4:
            return False
        if self.direct_a16_scope not in ("historical", "joined"):
            raise ValueError(f"Unknown Fragment schedule {self.direct_a16_scope}")
        return name not in STYLE or self.style_fragment

    def direct_metadata(self):
        banks = [part for packets in self.fragment_packets.values() for _, part in packets]
        return dict(scope=self.direct_a16_scope, backend="verified historical SM120 Fragment",
                    gate_up=self.direct_a16_scope, projection_banks=len(banks),
                    affines="BF16 QG128 scale/center, FP32 GEMM accumulation",
                    pai_bf16_residual_norm=self.pai is not None,
                    extra_fragment_bytes=sum(part.words.nbytes + part.scale.nbytes + part.center.nbytes
                                             + (0 if part.bias is None else part.bias.nbytes) for part in banks),
                    added_patch_physical_k=1152, recomputed_styles=self.style_fragment)

    def _prepare(self, site, rows):
        name, layer, (k, n, _), *_ = site
        source = self.sources[name, layer]
        options = dict(model="pi05", rows=rows, scratch=self.fragment_scratch)
        if name in BOUNDARIES:
            return [(name, FragmentProjection(source.words, source.scale, source.center, source.k, widths=(4,),
                                              physical_shape=BOUNDARIES[name], runtime_shape=(k, n), **options))]
        if name in STYLE:
            return [(name, FragmentProjection(source.words, source.scale, source.center, source.k, widths=(4,),
                                              runtime_shape=(k, n), **options))]
        if name in SPLIT and self.direct_a16_scope == "joined":
            return [(name, FragmentProjection(source.words, source.scale, source.center, source.k,
                                              runtime_shape=(k, n), **options))]
        names = SPLIT.get(name, (name,))
        part_n = source.n // len(names)
        result = []
        for part_index, part in enumerate(names):
            refs = {bits: self.fragment_images[part, bits] for bits in (2, 4)}
            geometry = refs[4][1:3]
            if refs[2][1:3] != geometry:
                raise ValueError(f"Historical W2 and W4 physical shapes differ for {part}")
            columns = slice(part_index * part_n, (part_index + 1) * part_n)
            result.append((part, FragmentProjection(source.words[..., columns], source.scale[..., columns],
                                                    source.center[..., columns], source.k,
                                                    physical_shape=geometry, runtime_shape=(k, n // len(names)),
                                                    image_shas={bits: row[0] for bits, row in refs.items()}, **options)))
        return result

    def launch_direct(self, site, activation, output, rows, bits, stream):
        name, layer, (_, n, _), *_ = site
        key = name, layer, rows, self.direct_a16_scope if name in SPLIT else "shared"
        if key not in self.fragment_packets:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(f"Warm the π0.5 Fragment projection before capturing {key}")
            self.fragment_packets[key] = self._prepare(site, rows)
        packets = self.fragment_packets[key]
        span = n // len(packets)
        for position, (projection, bank) in enumerate(packets):
            if len(packets) == 1:
                pointer = output
            else:
                token = rows, span, stream
                if token not in self.fragment_merge:
                    self.fragment_merge[token] = bank.scale.new_empty((rows, span))
                pointer = self.fragment_merge[token].data_ptr()
            bank.launch_into(activation, pointer, rows, bits, stream)
            if pointer != output:
                self.check_native(self.copy_rows(output + 2 * position * span, 2 * n, pointer, 2 * span,
                                                 2 * span, rows, 3, stream), "join historical Gate and Up outputs")
            if self.direct_capture_receipts is not None:
                receipt = bank.describe(rows, bits)
                original = self.fragment_images.get((projection, bits))
                if original is not None and receipt["cubin_sha256"] == original[0]:
                    receipt["source_rows"] = original[3]
                self.direct_capture_receipts.append(dict(projection=name, archive_projection=projection, layer=layer,
                                                         **receipt))
        if self.record is not None:
            step = self.pipe._fp8_current_decoder_step if name.startswith("decoder_") else -1
            self.record.append((name, layer, step, bits, rows))

    def residual(self, residual, out, gate, count, stream):
        if self.pai is not None and self._direct_action_step():
            self._assert_no_action_pack()
            if count != 10 * 1024 or self.pending_fragment_residual is not None:
                raise ValueError("Unexpected Fragment BF16 residual producer")
            self.pending_fragment_residual = residual, out, gate
            return
        # The last high-bit Down writes back BF16 before AdaRMS. Its original
        # fused A4 terminal packet is only needed by the NVFP4 action output.
        if self.direct_a16_scope != "disabled" and self.wide_action() and self.partial is not None:
            dst, rows, n, splits, a, scalar, weights, layer, name = self.partial
            if name == "decoder_ffn_down_w" and layer == 17:
                if dst != out or rows * n != count or not scalar or self.residual_norm.pending is not None:
                    raise ValueError("Unexpected final high-bit Down residual")
                self.call(self.chain.lib.pi05_chain_residual, self.parts.data_ptr(), a, weights,
                          residual, gate, count, splits, stream)
                self.partial = None
                return
        return super().residual(residual, out, gate, count, stream)

    def norm(self, x, weight, style, out, gate, rows, width, eps, stream):
        if self.pending_fragment_residual is None:
            return super().norm(x, weight, style, out, gate, rows, width, eps, stream)
        residual, delta, old_gate = self.pending_fragment_residual
        if (x, gate, rows, width) != (residual, old_gate, 10, 1024) or not self._direct_action_step():
            raise ValueError("The Fragment residual and its next AdaRMS consumer lost their shared buffers")
        self.call(self.pai, delta, residual, old_gate, weight, style, out, gate, rows, eps, stream)
        self.pending_fragment_residual = None

    def verify_pai(self):
        if self.pai is None:
            return None
        stream = torch.cuda.current_stream().cuda_stream
        rng = torch.Generator(device="cuda").manual_seed(2026112901)
        args = dict(device="cuda", dtype=torch.bfloat16, generator=rng)
        mismatches = []
        for _ in range(4):
            delta, old_residual, old_gate = [torch.randn((10, 1024), **args) for _ in range(3)]
            weight = torch.randn((1024,), **args)
            style = torch.randn((10, 3072), **args)
            expected, actual = old_residual.clone(), old_residual.clone()
            norm, test_norm = torch.empty_like(delta), torch.empty_like(delta)
            gate, test_gate = old_gate.clone(), old_gate.clone()
            self.fvk.gate_mul_residual(expected.data_ptr(), delta.data_ptr(), gate.data_ptr(), 10 * 1024, stream=stream)
            self.fvk.ada_rms_norm_style(expected.data_ptr(), weight.data_ptr(), style.data_ptr(), norm.data_ptr(),
                                       gate.data_ptr(), 10, 1024, 1.e-6, stream=stream)
            self.call(self.pai, delta.data_ptr(), actual.data_ptr(), test_gate.data_ptr(), weight.data_ptr(),
                      style.data_ptr(), test_norm.data_ptr(), test_gate.data_ptr(), 10, 1.e-6, stream)
            mismatches.append([int((a != b).sum()) for a, b in ((expected, actual), (norm, test_norm), (gate, test_gate))])
        if any(any(row) for row in mismatches):
            raise ValueError(f"FlashRT-PAI consumer does not preserve BF16 output bits: {mismatches}")
        return {"status": "PASS", "synthetic_bf16_cases": len(mismatches), "mismatches": mismatches}

    def install_direct_consumers(self):
        super().install_direct_consumers()
        original = self.residual_norm.final_norm

        def final_norm(x, weight, style, out, gate, rows, width, eps, stream):
            if self.direct_a16_scope == "disabled":
                return original(x, weight, style, out, gate, rows, width, eps, stream)
            self._assert_no_action_pack()
            if self.pending_fragment_residual is not None:
                return self.norm(x, weight, style, out, gate, rows, width, eps, stream)
            return self.fvk.ada_rms_norm_style(x, weight, style, out, gate, rows, width, eps, stream=stream)

        self.residual_norm.final_norm = final_norm
