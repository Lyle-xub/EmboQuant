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


def install_consumers(pipe):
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
        return s

    patch_method(pipe, "_decoder_layer", rewrite)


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
            if self.next_act is not None:
                x, size, buf = self.next_act
                if (x, size) != (activation, k) or pk != k or not fused_norm:
                    raise ValueError(f"Fused activation did not correspond to {name}/{layer}")
                self.next_act = None
            else:
                buf = self.prepare_packet(activation, k, pk, rows, stream)
            weight, weight_sf = self.fragments[name, layer]
            self.check_native(self.matmul(self.q.data_ptr(), self.sf.data_ptr(), weight.data_ptr(), weight_sf.data_ptr(),
                                           self.parts.data_ptr(), rows, n, pk, cfg, self.mode.endswith("-pdl"), stream),
                              "native W4A4 skinny")
            split = pk // self.chunk(cfg)
            if (fused_norm and name in TARGETS) or (self.mode == "fused-pdl" and name == GATE):
                if self.partial is not None:
                    raise ValueError("A skinny partial result was not consumed")
                self.partial = output, rows, n, split, buf, weight_alpha.data_ptr()
            else:
                self.call(self.bridge.pi05_w4_reduce, self.parts.data_ptr(), self.scales[buf].data_ptr(),
                          weight_alpha.data_ptr(), output, None, rows, n, split, stream)
        if self.record is not None:
            self.record.append((name, layer, self.pipe._fp8_current_decoder_step, 4, rows))

    def norm(self, x, weight, style, out, gate, m, k, eps, stream):
        if self.mode not in ("fused-pdl", "selective-pdl"):
            return self.fvk.ada_rms_norm_style(x, weight, style, out, gate, m, k, eps, stream=stream)
        if self.next_act is not None:
            raise ValueError("Overwriting an unconsumed activation")
        self.call(self.bridge.pi05_w4_norm_pack, x, weight, style, gate, self.q.data_ptr(), self.sf.data_ptr(),
                  self.scales[0].data_ptr(), m, k, eps, stream)
        self.next_act = out, k, 0

    def geglu(self, merged, out, m, hidden, stream):
        if self.mode != "fused-pdl":
            return self.fvk.gate_geglu_merged(merged, out, m, hidden, stream=stream)
        source, rows, n, splits, buf, w_alpha = self.partial
        if (source, rows, n) != (merged, m, 2*hidden) or self.next_act is not None:
            raise ValueError("GeGLU cannot consume an unrelated partial tile")
        dst = 1-buf
        self.call(self.bridge.pi05_w4_geglu_pack, self.parts.data_ptr(), self.scales[buf].data_ptr(), w_alpha,
                  self.q.data_ptr(), self.sf.data_ptr(), self.scales[dst].data_ptr(), m, hidden, splits, stream)
        self.next_act = out, hidden, dst
        self.partial = None

    def residual(self, residual, out, gate, count, stream):
        if self.mode not in ("fused-pdl", "selective-pdl"):
            return self.fvk.gate_mul_residual(residual, out, gate, count, stream=stream)
        source, m, n, splits, buf, w_alpha = self.partial
        if source != out or m*n != count:
            raise ValueError("Residual type or shape differs from the requested projection")
        self.call(self.bridge.pi05_w4_reduce, self.parts.data_ptr(), self.scales[buf].data_ptr(), w_alpha,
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
    bank = Bank(pipe, fvk, bridge, base/"20261128-pi05-ae-slice-tiered/build/libpi05_ae_tiered.so",
                base/"20261128-pi05-one-block-pdl/build-v3/libpi05_skinny_pdl.so")
    runtime = full.FullPointerQuery(model, bank, stream, bounds)
    signature = tuple(("compute", None) for _ in range(10))

    with torch.cuda.stream(stream):
        decoder = pipe._decoder_layer
        full.configure_vision(model)
        full.install(model, bank)
        pipe._decoder_layer = decoder
        install_consumers(pipe)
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

        graphs, timing, dispatch, audits = {}, {}, {}, {}
        for arm in ARMS:
            bank.mode = arm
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
                    or json.loads(json.dumps(record["physical_projected_calls"])) != established
                    or audits[arm] != frozen or record["executed_body_steps"] != list(range(10))
                    or sum(r["skinny_cfg"] is not None for r in dispatch[arm]) != (360 if arm == OLD_TWO else 740)):
                raise ValueError(f"Unexpected actual W4A4 route in {arm}")
        save(args.out / "graph-proof.json", dict(capture=runtime.capture_evidence, dispatch=dispatch, style=styles))
        save(args.out / "inputs-read.json", audits)

        for rep in range(2):
            for index in range(8):
                for arm in ARMS:
                    full.run_query(runtime, graphs[arm], data, index)
        samples, actions = [], {arm: {} for arm in ARMS}
        for rep in range(manifest["repetitions"]):
            for index, row in enumerate(manifest["observations"]):
                shift = (rep+index) % len(ARMS)
                for rank, arm in enumerate(ARMS[shift:]+ARMS[:shift]):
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
        order = [dict(index=index, variant=arm) for index in (0, 2, 4, 6) for arm in ARMS]
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for row in order:
                full.run_query(runtime, graphs[row["variant"]], data, row["index"])
            stream.synchronize()
        prof.export_chrome_trace(str(args.out / "graph-trace.json.gz"))
        if sum(e.count for e in prof.key_averages() if "GraphLaunch" in e.key) != len(order):
            raise ValueError("Expected full Graph diagnostic replays")
    save(args.out / "profile-order.json", order)
    save(args.out / "samples.json", samples)
    for arm in ARMS:
        np.savez_compressed(args.out / f"actions-{arm}.npz", **actions[arm])
    save(args.out / "actual-config.json", dict(status="PASS", variants=ARMS, n_per_arm=24, reuse=False,
        activation_bits=4, weight_bits=4, weight_source="MoBiQuant W4 prefix (two planes), cached NVFP4 at loading",
        fingerprint=manifest["archive_sha256"], checkpoint_sha256=checkpoint, fused_library_sha256=full.sbq.file_sha(bridge)))
    print({arm: {key: float(np.median([row[key] for row in samples if row["variant"] == arm]))
                 for key in ("wall_ms", "vision_ms", "prefix_ms", "decoder_ms")} for arm in ARMS}, flush=True)


if __name__ == "__main__":
    main()
