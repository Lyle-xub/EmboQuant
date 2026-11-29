"""Uniform MoBiQuant W4A4 with shape-specific VLM and fused skinny actions."""

import argparse
import ctypes as ct
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

import pi05_full_w4a4 as full
from pi05_sbq_opt_v2 import joined_method, patch_method
from pi05_w4a4_all_skinny import AllSkinnyBank, load_model
from pi05_w4a4_skinny import TARGETS


ARMS = (("action-skinny", "skinny-pdl", "selective-pdl") if os.environ.get("PI05_W4A4_SELECTIVE", "0") == "1"
        else ("two-skinny", "action-skinny", "fused-pdl"))
OLD_TWO = "two-skinny"
STAGES = ("vision_encoder", "transformer_encoder", "transformer_decoder")
GATE = "decoder_ffn_gate_up_w"
DOWN = "decoder_ffn_down_w"
ATTN_OUT = "decoder_attn_o_w"
SPLIT_ARMS = ("selective-pdl", "selective-pdl-split-kv")


def install_consumers(pipe, split_kv=False, fused_rope=False):
    def rewrite(source):
        s = joined_method(source, "decoder", "ds", "DEC_H", "DEC_D", "x_normed_buf")
        replacements = (("fvk.ada_rms_norm_style(", "self._w4a4_bank.norm(", 2),
                        ("fvk.gate_mul_residual(", "self._w4a4_bank.residual(", 2),
                        ("fvk.gate_geglu_merged(", "self._w4a4_bank.geglu(", 2))
        for old, new, count in replacements:
            # The original stage includes an unused FP8 GeGLU branch. Only
            # the runtime BF16 branch is active in all three configurations.
            if s.count(old) != count:
                raise ValueError(f"Unexpected number of decoder consumers for {old}: {s.count(old)}")
            s = s.replace(old, new)
        if split_kv:
            if s.count("self.attn.run(") != 1:
                raise ValueError("Unexpected decoder attention entry")
            s = s.replace("self.attn.run(", "self._split_kv.run(")
        if fused_rope:
            for name in ("qkv_split_rope", "qkv_split_rope_devpos"):
                anchor = f"fvk.{name}("
                if s.count(anchor) != 1:
                    raise ValueError(f"Unexpected decoder {name} dispatch")
                s = s.replace(anchor, f"self._w4a4_bank.chain.{name}(")
        return s

    patch_method(pipe, "_decoder_layer", rewrite)


class SplitKV:
    def __init__(self, pipe, path):
        self.pipe, self.enabled = pipe, False
        self.lib = lib = ct.CDLL(str(path))
        p, i = ct.c_void_p, ct.c_int
        lib.pi05_split_kv.argtypes = [p, p, p, p, i, i, p, p, p]
        lib.pi05_split_kv_workspace.argtypes = [i]
        lib.pi05_split_kv_workspace.restype = ct.c_size_t
        self.max_kv = pipe.encoder_seq_len + 10
        self.scratch = torch.empty(lib.pi05_split_kv_workspace(self.max_kv), device="cuda", dtype=torch.float32)

    def run(self, stage, layer, *, q_seq, kv_seq, stream):
        pipe = self.pipe
        if not self.enabled:
            return pipe.attn.run(stage, layer, q_seq=q_seq, kv_seq=kv_seq, stream=stream)
        if stage != "decoder" or q_seq != 10 or kv_seq > self.max_kv:
            raise ValueError("Unexpected geometry for the dedicated π0.5 decoder attention")
        k, v = pipe._enc_kv_layer_ptrs(layer, offset_tokens=0)
        valid = pipe.attn.dec_seqused.data_ptr() if pipe._fixed_shape else 0
        q, out = (pipe._attn_ptrs[key] for key in ("dec_Q", "dec_O"))
        if not q or not out:
            raise ValueError("Missing packed decoder Q or O")
        Bank.check_native(self.lib.pi05_split_kv(q, k, v, out, q_seq, kv_seq, valid, self.scratch.data_ptr(), stream),
                          "dedicated split-KV")
        return out


class Bank(AllSkinnyBank):
    def __init__(self, pipe, fvk, bridge, raw_pack, events):
        super().__init__(pipe, fvk)
        self.bridge = ct.CDLL(str(bridge))
        self.raw = ct.CDLL(str(raw_pack))
        self.events = ct.CDLL(str(events))
        p, i = ct.c_void_p, ct.c_int
        self.raw.ae_tiered_pack.argtypes = [p]*4 + [i]*4 + [p]
        self.bridge.pi05_w4_norm_pack.argtypes = [p]*7 + [i, i, ct.c_float, p]
        self.bridge.pi05_w4_geglu_pack.argtypes = [p]*6 + [i]*3 + [p]
        self.bridge.pi05_w4_reduce.argtypes = [p]*5 + [i]*3 + [p]
        self.events.pi05_event_new.argtypes = [ct.POINTER(p)]
        self.events.pi05_event_mark.argtypes = [p, p]
        self.events.pi05_event_ms.argtypes = [ct.POINTER(ct.c_float), p, p]
        self.q = torch.empty((10, 4096//2), device="cuda", dtype=torch.uint8)
        self.sf = torch.empty((10, 4096//16), device="cuda", dtype=torch.uint8)
        self.scales = [torch.empty(10, device="cuda", dtype=torch.float32) for _ in range(2)]
        self.padded_action = torch.zeros((10, 128), device="cuda", dtype=torch.bfloat16)
        self.next_act, self.partial, self.stamps = None, None, None
        self.chain = None
        self.residual_norm = None

    def call(self, fn, *args):
        self.check_native(fn(*args), fn.__name__)

    def prepare_packet(self, x, k, pk, rows, stream):
        if pk != k:
            if (k, pk, rows) != (32, 128, 10):
                raise ValueError("Unexpected action boundary padding")
            self.check_native(self.copy_rows(self.padded_action.data_ptr(), 2*pk, x, 2*k, 2*k, rows, 3,
                                             ct.c_void_p(stream)), "pad the 32-component action")
            x = self.padded_action.data_ptr()
        self.call(self.raw.ae_tiered_pack, x, self.q.data_ptr(), self.sf.data_ptr(),
                  self.scales[0].data_ptr(), rows, pk, 4, 0, stream)
        return 0

    def launch(self, site, activation, output, rows, stream):
        name, layer, (k, n, pk), _, _, weight_alpha = site
        is_decoder = name.startswith("decoder_") and rows == 10
        use_native = name in TARGETS if self.mode == OLD_TWO else is_decoder
        cfg = self.chosen[rows, n, pk] if use_native else None
        if self.dispatch is not None:
            self.dispatch.append(dict(name=name, layer=layer, rows=rows, k=k, n=n, pk=pk, skinny_cfg=cfg,
                                      bits=4, pdl=self.mode.endswith("-pdl") and use_native))
        if not use_native:
            return full.NVFP4.launch(self, site, activation, output, rows, stream)
        if self.mode == OLD_TWO:
            self.skinny(site, activation, output, rows, stream, cfg)
        else:
            fused_norm = self.mode in ("fused-pdl", "selective-pdl")
            chain = self.chain
            if chain is not None and chain.calibrating and name in (ATTN_OUT, DOWN):
                chain.observe(name, layer, activation, rows*k, stream)
            weight, weight_sf = self.fragment(name, layer)
            weight_args = (weight.data_ptr(), weight_sf.data_ptr(), self.parts.data_ptr(), rows, n, pk, cfg,
                           self.mode.endswith("-pdl"), stream)
            onload = chain is not None and chain.enabled("o-onload") and name == ATTN_OUT
            if self.next_act is not None:
                x, size, scale, scalar = self.next_act
                if (x, size) != (activation, k) or pk != k or not fused_norm or onload:
                    raise ValueError(f"Fused activation did not correspond to {name}/{layer}")
                self.next_act = None
            elif onload:
                scale, scalar = chain.scale(name, layer), True
            else:
                buf = self.prepare_packet(activation, k, pk, rows, stream)
                scale, scalar = self.scales[buf].data_ptr(), False
            if onload:
                self.call(self.fvk.nvfp4_skinny_gemm_bf16_act, activation, scale, *weight_args)
            else:
                self.check_native(self.matmul(self.q.data_ptr(), self.sf.data_ptr(), *weight_args), "native W4A4 skinny")
            split = pk // self.chunk(cfg)
            if ((fused_norm and name in TARGETS) or (self.mode == "fused-pdl" and name == GATE)
                    or (chain is not None and chain.defer(name))):
                if self.partial is not None:
                    raise ValueError("A skinny partial result was not consumed")
                self.partial = output, rows, n, split, scale, scalar, weight_alpha.data_ptr(), layer, name
            else:
                if scalar:
                    raise ValueError("Calibrated activation needs a scalar-scale consumer")
                self.call(self.bridge.pi05_w4_reduce, self.parts.data_ptr(), scale, weight_alpha.data_ptr(),
                          output, None, rows, n, split, stream)
        if self.record is not None:
            self.record.append((name, layer, self.pipe._fp8_current_decoder_step, 4, rows))

    def fragment(self, name, layer):
        return self.fragments[name, layer]

    def norm(self, x, weight, style, out, gate, m, k, eps, stream):
        if self.mode not in ("fused-pdl", "selective-pdl"):
            return self.fvk.ada_rms_norm_style(x, weight, style, out, gate, m, k, eps, stream=stream)
        if self.next_act is not None:
            raise ValueError("Overwriting an unconsumed activation")
        if self.residual_norm is not None and self.residual_norm.pending is not None:
            self.residual_norm.consume(x, weight, style, gate, m, k, eps, stream)
        else:
            self.call(self.bridge.pi05_w4_norm_pack, x, weight, style, gate, self.q.data_ptr(), self.sf.data_ptr(),
                      self.scales[0].data_ptr(), m, k, eps, stream)
        self.next_act = out, k, self.scales[0].data_ptr(), False

    def geglu(self, merged, out, m, hidden, stream):
        calibrated = self.chain is not None and self.chain.enabled("geglu-calibrated")
        if self.mode != "fused-pdl" and not calibrated:
            return self.fvk.gate_geglu_merged(merged, out, m, hidden, stream=stream)
        source, rows, n, splits, scale, scalar, w_alpha, layer, _ = self.partial
        if (source, rows, n) != (merged, m, 2*hidden) or self.next_act is not None or scalar:
            raise ValueError("GeGLU cannot consume an unrelated partial tile")
        if calibrated:
            if (m, hidden) != (10, 4096):
                raise ValueError("Unsupported calibrated GeGLU geometry")
            dst = self.chain.scale(DOWN, layer)
            self.call(self.chain.lib.pi05_chain_geglu, self.parts.data_ptr(), scale, w_alpha, dst,
                      self.q.data_ptr(), self.sf.data_ptr(), splits, stream)
        else:
            dst = self.scales[1].data_ptr()
            self.call(self.bridge.pi05_w4_geglu_pack, self.parts.data_ptr(), scale, w_alpha,
                      self.q.data_ptr(), self.sf.data_ptr(), dst, m, hidden, splits, stream)
        self.next_act = out, hidden, dst, calibrated
        self.partial = None

    def residual(self, residual, out, gate, count, stream):
        if self.mode not in ("fused-pdl", "selective-pdl"):
            return self.fvk.gate_mul_residual(residual, out, gate, count, stream=stream)
        source, m, n, splits, scale, scalar, w_alpha, layer, name = self.partial
        if source != out or m*n != count:
            raise ValueError("Residual type or shape differs from the requested projection")
        if self.residual_norm is not None and self.residual_norm.defer_residual(
            name, layer, residual, gate, m, n, splits, scale, scalar, w_alpha
        ):
            self.partial = None
            return
        if scalar:
            self.call(self.chain.lib.pi05_chain_residual, self.parts.data_ptr(), scale, w_alpha,
                      residual, gate, m*n, splits, stream)
        else:
            self.call(self.bridge.pi05_w4_reduce, self.parts.data_ptr(), scale, w_alpha,
                      residual, gate, m, n, splits, stream)
        self.partial = None

    def create_timing(self):
        output = {}
        for label in STAGES:
            a, b = ct.c_void_p(), ct.c_void_p()
            self.call(self.events.pi05_event_new, ct.byref(a))
            self.call(self.events.pi05_event_new, ct.byref(b))
            output[label] = a, b
        return output

    def stamp(self, label, original):
        def run(*args, **kwargs):
            stream = kwargs.get("stream", args[0] if args else 0)
            if self.stamps is not None:
                self.call(self.events.pi05_event_mark, self.stamps[label][0], stream)
            result = original(*args, **kwargs)
            if self.stamps is not None:
                self.call(self.events.pi05_event_mark, self.stamps[label][1], stream)
            return result
        return run

    def elapsed(self, stamps):
        result = []
        for label in STAGES:
            ms = ct.c_float()
            self.call(self.events.pi05_event_ms, ct.byref(ms), *stamps[label])
            result.append(ms.value)
        return result


@torch.inference_mode()
def main():
    from flash_rt import flash_rt_kernels as fvk
    from torch.profiler import ProfilerActivity, profile

    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("run", "out", "model_root"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    residual_norm_test = os.environ.get("PI05_W4A4_RES_NORM", "0") == "1"
    chain_test = residual_norm_test or os.environ.get("PI05_W4A4_CHAIN", "0") == "1"
    split_kv_test = chain_test or os.environ.get("PI05_W4A4_SPLIT_KV", "0") == "1"
    if residual_norm_test:
        from pi05_w4a4_residual_norm import ARMS as chain_arms, ResidualChain as Chain, patch_final_norm
        arms = chain_arms
    elif chain_test:
        from pi05_w4a4_chain import ARMS as chain_arms, Chain
        arms = chain_arms
    else:
        arms = SPLIT_ARMS if split_kv_test else ARMS
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != "NVIDIA GeForce RTX 5090":
        raise ValueError("Expected a physical RTX 5090")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    sys.path.insert(0, os.environ["PI05_PLANES_ROOT"])
    base = args.run.parent
    prior = base / "20261128-pi05-all-skinny-w4a4/arms/pi05/paired-v1"
    old = json.loads((prior / "actual-config.json").read_text())
    previous = json.loads((prior / "graph-proof.json").read_text())
    established = previous["capture"]["all-skinny"]["physical_projected_calls"]
    frozen = json.loads((prior / "inputs-read.json").read_text())["all-skinny"]
    tune = json.loads((prior / "tuning.json").read_text())
    original = json.loads((base / "20261128-pi05-d2-uniform-w2/arms/pi05/paired-v1/installation.json").read_text())
    Bank.archived = {(row["name"], row["layer"]): row["planes_sha256"] for row in original["banks"]}
    archive = args.run / "inputs/requests.npz"
    manifest = json.loads(archive.with_name("manifest.json").read_text())
    if full.sbq.file_sha(archive) != manifest["archive_sha256"] or manifest["archive_sha256"] != old["fixture_sha256"]:
        raise ValueError("Frozen fixture hash differs")
    with np.load(archive, allow_pickle=False) as value:
        data = dict(value)
    model, bounds, ids, checkpoint = load_model(args.model_root, data)
    if full.sbq.file_sha(Path(fvk.__file__)) != old["native_kernel_sha256"] or checkpoint != old["checkpoint_sha256"]:
        raise ValueError("Model or binary has changed")
    save = full.sbq.save
    pipe = model.pipeline
    stream = torch.cuda.Stream()
    torch.cuda.synchronize()
    bridge = args.run / "build/libpi05_w4a4_fused.so"
    split_kv_lib = args.run / "build/libpi05_denoise_consumers.so"
    bank = Bank(pipe, fvk, bridge, base/"20261128-pi05-ae-slice-tiered/build/libpi05_ae_tiered.so",
                base/"20261128-pi05-one-block-pdl/build-v3/libpi05_skinny_pdl.so")
    runtime = full.FullPointerQuery(model, bank, stream, bounds)
    signature = tuple(("compute", None) for _ in range(10))

    with torch.cuda.stream(stream):
        decoder = pipe._decoder_layer
        full.configure_vision(model)
        full.install(model, bank)
        pipe._decoder_layer = decoder
        install_consumers(pipe, split_kv=split_kv_test, fused_rope=chain_test)
        if residual_norm_test:
            patch_final_norm(pipe)
        if split_kv_test:
            pipe._split_kv = SplitKV(pipe, split_kv_lib)
        pipe.gemm, pipe._w4a4_bank = bank, bank
        for label in STAGES:
            setattr(pipe, label, bank.stamp(label, getattr(pipe, label)))
        decoder_calls = [row for row in established if row[0].startswith("decoder_")]
        sites = bank.shapes_for(decoder_calls)
        shapes = bank.prepare_native(sites, stream.cuda_stream)
        bank.chosen = {(r["rows"], r["n"], r["padded_k"]): r["selected"] for r in tune if r["rows"] == 10}
        if any(bank.chosen[shape] not in cfg for shape,cfg in shapes.items()):
            raise ValueError("Archived small-row tuning has incompatible shapes")
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            styles = full.prepare_styles(model, bank)
            stream.synchronize()
        if len(styles) != 390 or sum(item.count for item in prof.key_averages()
                                     if "GemmUniversal" in item.key and "float_e2m1" in item.key) != 390:
            raise ValueError("Expected all 390 time and AdaRMS projections to execute W4A4")
        prof.export_chrome_trace(str(args.out / "style-trace.json.gz"))
        if bank.evidence != json.loads((prior / "weight-source-proof.json").read_text()):
            raise ValueError("MoBiQuant W4 source differs")
        save(args.out / "weight-source-proof.json", bank.evidence)
        if chain_test:
            bank.mode = "selective-pdl"
            pipe._split_kv.enabled = True
            bank.chain = Chain(bank, args.run / "build/libpi05_w4a4_chain.so")
            bank.chain.calibrate(args, runtime, data, signature)

        graphs, timing, dispatch, audits = {}, {}, {}, {}
        for arm in arms:
            bank.mode = "selective-pdl" if split_kv_test else arm
            if split_kv_test:
                pipe._split_kv.enabled = chain_test or arm == SPLIT_ARMS[1]
            if chain_test:
                bank.chain.arm = arm
            runtime.feed(*full.frozen_request(data, 0))
            runtime.body(signature, set())
            runtime.read()
            timing[arm] = bank.stamps = bank.create_timing()
            bank.dispatch = []
            runtime.feed(*full.frozen_request(data, 0))
            graphs[arm] = runtime.graph_for(arm, signature, set())
            dispatch[arm], bank.dispatch, bank.stamps = bank.dispatch, None, None
            audits[arm] = full.qualify(runtime, data, manifest, ids, graphs[arm])
            record = runtime.capture_evidence[arm]
            if (bank.partial is not None or bank.next_act is not None
                    or (residual_norm_test and bank.residual_norm.pending is not None)
                    or json.loads(json.dumps(record["physical_projected_calls"])) != established
                    or audits[arm] != frozen or record["executed_body_steps"] != list(range(10))
                    or sum(r["skinny_cfg"] is not None for r in dispatch[arm]) != (360 if arm == OLD_TWO else 740)):
                raise ValueError(f"Unexpected actual W4A4 route in {arm}")
        if split_kv_test and any(record != dispatch[arms[0]] for record in dispatch.values()):
            raise ValueError("W4A4 projection or PDL dispatch changed with split-KV")
        save(args.out / "graph-proof.json", dict(capture=runtime.capture_evidence, dispatch=dispatch, style=styles))
        save(args.out / "inputs-read.json", audits)

        for rep in range(2):
            for index in range(8):
                for arm in arms:
                    full.run_query(runtime, graphs[arm], data, index)
        samples, actions = [], {arm: {} for arm in arms}
        for rep in range(manifest["repetitions"]):
            for index, row in enumerate(manifest["observations"]):
                shift = (rep+index) % len(arms)
                for rank, arm in enumerate(arms[shift:]+arms[:shift]):
                    stream.synchronize()
                    begin = time.perf_counter_ns()
                    output = full.run_query(runtime, graphs[arm], data, index)
                    ms = (time.perf_counter_ns() - begin)/1e6
                    if output.shape != (10, 7) or not np.isfinite(output).all():
                        raise ValueError(f"Invalid actions in {arm}")
                    filename = f"r{rep}-q{index}"
                    actions[arm][filename] = output
                    stream.synchronize()
                    a, b, c = bank.elapsed(timing[arm])
                    samples.append(dict(variant=arm, rep=rep, index=index, sequence=row["sequence"], frame=row["frame"],
                                        seed=row["seed"], order=rank, action=filename, wall_ms=ms, vision_ms=a,
                                        prefix_ms=b, decoder_ms=c, vlm_ms=a+b))
        order = [dict(index=index, variant=arm) for index in (0, 2, 4, 6) for arm in arms]
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for row in order:
                full.run_query(runtime, graphs[row["variant"]], data, row["index"])
            stream.synchronize()
        prof.export_chrome_trace(str(args.out / "graph-trace.json.gz"))
        if sum(e.count for e in prof.key_averages() if "GraphLaunch" in e.key) != len(order):
            raise ValueError("Expected full Graph diagnostic replays")
    save(args.out / "profile-order.json", order)
    save(args.out / "samples.json", samples)
    for arm in arms:
        np.savez_compressed(args.out / f"actions-{arm}.npz", **actions[arm])
    config = dict(status="PASS", variants=arms, n_per_arm=24, reuse=False,
        activation_bits=4, weight_bits=4, weight_source="MoBiQuant W4 prefix (two planes), cached NVFP4 at loading",
        fingerprint=manifest["archive_sha256"], checkpoint_sha256=checkpoint, fused_library_sha256=full.sbq.file_sha(bridge))
    if split_kv_test:
        config.update(pdl=True, split_kv_sha256=full.sbq.file_sha(split_kv_lib), decoder_attention={
            arm: "dedicated split-KV" if chain_test or arm == SPLIT_ARMS[1] else "FA2" for arm in arms})
    if chain_test:
        config.update(bank.chain.config)
    save(args.out / "actual-config.json", config)
    print({arm: {key: float(np.median([row[key] for row in samples if row["variant"] == arm]))
                 for key in ("wall_ms", "vision_ms", "prefix_ms", "decoder_ms")} for arm in arms}, flush=True)


if __name__ == "__main__":
    main()
