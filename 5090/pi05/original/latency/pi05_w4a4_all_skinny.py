"""Measure all-projection FlashRT skinny NVFP4 on the π0.5 LIBERO fixture."""

import argparse
from collections import Counter
import ctypes as ct
import json
import os
from pathlib import Path
import statistics
import sys
import time

import numpy as np
import torch
import triton
import triton.language as tl

import pi05_full_w4a4 as full
from pi05_mobiquant_w4a4 import MoBiQuantW4Bank
from pi05_w4a4_skinny import TARGETS, linear_scales, sum_partials_to_bf16


ARMS = ("two-skinny", "all-skinny")
STYLE = ("decoder_time_emb", "decoder_style_attn", "decoder_style_ffn", "decoder_style_final")


@triton.jit
def reduce_many_parts(parts, alpha, output_address, elements, splits, tile: tl.constexpr):
    i = tl.program_id(0) * tile + tl.arange(0, tile)
    acc = tl.full((tile,), 0, tl.float32)
    for split in range(splits):
        acc += tl.load(parts + split * elements + i, i < elements, 0)
    output = output_address.to(tl.pointer_type(tl.bfloat16))
    tl.store(output + i, (acc * tl.load(alpha)).to(tl.bfloat16), i < elements)


class AllSkinnyBank(MoBiQuantW4Bank):
    def __init__(self, pipe, fvk):
        super().__init__(pipe, fvk)
        self.sites, self.fragments, self.activation_scratch, self.chosen = {}, {}, {}, {}
        self.mode = ARMS[0]
        self.dispatch = None
        self.supports = self.lib._ZN8flash_rt12nvfp4_skinny15config_supportsEiii
        self.supports.argtypes, self.supports.restype = [ct.c_int] * 3, ct.c_bool
        self.chunk = self.lib._ZN8flash_rt12nvfp4_skinny14config_k_chunkEi
        self.chunk.argtypes, self.chunk.restype = [ct.c_int], ct.c_int
        count = self.lib._ZN8flash_rt12nvfp4_skinny12config_countEv
        count.argtypes, count.restype = [], ct.c_int
        self.configs = range(count())

    def pack(self, weight, name, layer=None):
        key = name, layer
        if key not in self.sites:
            self.sites[key] = super().pack(weight, name, layer)
        return self.sites[key]

    def shapes_for(self, reference):
        samples = {}
        for name, layer, _, width, rows in reference:
            if width != 4:
                raise ValueError("Expected the prior full W4A4 projection sequence")
            site = self.sites[name, layer]
            shape = rows, site[2][1], site[2][2]
            samples.setdefault(shape, {})[name, layer] = site
        return samples

    def prepare_native(self, samples, stream):
        forced = {(10, 1024, k): cfg for cfg, k, _ in TARGETS.values()}
        shapes = {}
        for shape, sites in samples.items():
            m, n, pk = shape
            accepted = [cfg for cfg in self.configs if self.supports(cfg, n, pk)
                        and (m <= 32 or self.chunk(cfg) != 2048)]
            if shape in forced:
                accepted = [forced[shape]]
            if not accepted:
                raise ValueError(f"No FlashRT skinny geometry for {shape}")
            shapes[shape] = accepted
            for key, site in sites.items():
                if key in self.fragments:
                    continue
                _, _, (_, _, _), code, scales, _ = site
                flat = torch.empty((n, pk // 16), device="cuda", dtype=torch.uint8)
                packed_sf = torch.empty_like(flat)
                packed = torch.empty_like(code)
                linear_scales(scales, flat, n, pk)
                self.check_native(self.pack_layout(code.data_ptr(), flat.data_ptr(), packed.data_ptr(),
                                                  packed_sf.data_ptr(), n, pk, stream), "skinny native weight reorder")
                self.fragments[key] = packed, packed_sf
        capacity = max(m * n * (k // self.chunk(cfg)) for (m, n, k), cfgs in shapes.items() for cfg in cfgs)
        self.parts = torch.empty(capacity, device="cuda", dtype=torch.float32)
        return shapes

    def skinny(self, site, activation, output, rows, stream, cfg):
        name, layer, (k, n, pk), _, _, alpha = site
        key = rows, k
        if key not in self.activation_scratch:
            opts = dict(device="cuda", dtype=torch.uint8)
            padded = torch.zeros((rows, pk), device="cuda", dtype=torch.bfloat16) if pk != k else None
            data = torch.empty((rows, pk // 2), **opts)
            sf = torch.zeros(self.fvk.nvfp4_sf_swizzled_bytes(rows, pk), **opts)
            flat = torch.empty((rows, pk // 16), **opts)
            self.activation_scratch[key] = padded, data, sf, flat
        padded, data, sf, flat = self.activation_scratch[key]
        if padded is not None:
            self.check_native(self.copy_rows(padded.data_ptr(), 2 * pk, activation, 2 * k, 2 * k,
                                             rows, 3, ct.c_void_p(stream)), "skinny activation padding")
            activation = padded.data_ptr()
        self.fvk.quantize_bf16_to_nvfp4_swizzled_v2(activation, data.data_ptr(), sf.data_ptr(), rows, pk, stream)
        linear_scales(sf, flat, rows, pk)
        w, wsf = self.fragments[name, layer]
        self.check_native(self.matmul(data.data_ptr(), flat.data_ptr(), w.data_ptr(), wsf.data_ptr(),
                                     self.parts.data_ptr(), rows, n, pk, cfg, False, stream), "FlashRT skinny GEMM")
        count, splits = rows * n, pk // self.chunk(cfg)
        if splits <= 8:
            sum_partials_to_bf16[(triton.cdiv(count, 256),)](
                self.parts, alpha, output, count, splits, 256, num_warps=4, enable_fp_fusion=False)
        else:
            reduce_many_parts[(triton.cdiv(count, 256),)](
                self.parts, alpha, output, count, splits, 256, num_warps=4, enable_fp_fusion=False)

    def launch(self, site, activation, output, rows, stream):
        name, layer, (_, n, pk), *_ = site
        use_skinny = self.mode == ARMS[1] or name in TARGETS
        cfg = self.chosen[rows, n, pk] if use_skinny else None
        if self.dispatch is not None:
            self.dispatch.append((name, layer, rows, n, pk, cfg))
        if not use_skinny:
            return full.NVFP4.launch(self, site, activation, output, rows, stream)
        self.skinny(site, activation, output, rows, stream, cfg)
        if self.record is not None:
            step = self.pipe._fp8_current_decoder_step if name.startswith("decoder_") else -1
            self.record.append((name, layer, step, 4, rows))


def tune(bank, runtime, samples, candidates):
    torch.manual_seed(7890)
    stream, raw = runtime.stream, runtime.raw
    result = []
    for shape, configs in candidates.items():
        m, n, pk = shape
        examples = list(samples[shape].values())
        sites = [examples[0]] if len(examples) == 1 else [examples[0], examples[len(examples) // 2]]
        output = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
        inputs = [torch.randn((m, site[2][0]), device="cuda", dtype=torch.bfloat16) * .1 for site in sites]
        refs = []
        for site, x in zip(sites, inputs, strict=True):
            full.NVFP4.launch(bank, site, x.data_ptr(), output.data_ptr(), m, stream.cuda_stream)
            refs.append(output.float())
        records, graphs = {}, {}
        for cfg in configs:
            errors = []
            for site, x, ref in zip(sites, inputs, refs, strict=True):
                bank.skinny(site, x.data_ptr(), output.data_ptr(), m, stream.cuda_stream, cfg)
                error = (output.float() - ref).square().mean().sqrt() / ref.square().mean().sqrt()
                errors.append(float(error))
            records[cfg] = dict(config=cfg, split_k=pk // bank.chunk(cfg), relative_rms=errors, samples_us=[])
            if any(not np.isfinite(error) or error >= .005 for error in errors):
                continue
            graph = runtime.graph_class()
            stream.synchronize()
            graph.begin_capture(raw)
            for _ in range(3):
                for site, x in zip(sites, inputs, strict=True):
                    bank.skinny(site, x.data_ptr(), output.data_ptr(), m, stream.cuda_stream, cfg)
            graph.end_capture(raw)
            graph.replay(raw)
            graphs[cfg] = graph
        if not graphs:
            raise ValueError(f"No numerically verified skinny kernel for {shape}: {records}")
        keys = list(graphs)
        for rep in range(5):
            shift = rep % len(keys)
            for cfg in keys[shift:] + keys[:shift]:
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record(stream)
                for _ in range(3):
                    graphs[cfg].replay(raw)
                end.record(stream)
                end.synchronize()
                records[cfg]["samples_us"].append(start.elapsed_time(end) * 1000 / (9 * len(sites)))
        best = min(graphs, key=lambda cfg: statistics.median(records[cfg]["samples_us"]))
        bank.chosen[shape] = best
        result.append(dict(rows=m, n=n, padded_k=pk, selected=best, candidates=list(records.values())))
        print("tuned", shape, best, round(statistics.median(records[best]["samples_us"]), 2), flush=True)
    return result


def load_model(model_root, data):
    from flash_rt.frontends.torch.pi05_rtx import Pi05TorchFrontendRtx, _prompt_token_ids

    weights = model_root / "downloads/pi05"
    receipt = json.loads((weights / "checkpoint-verification.json").read_text())
    norm_file = model_root / "pi05/matched/norm_stats.json"
    tokenizer = weights / "paligemma_tokenizer.model"
    checkpoint = full.sbq.file_sha(weights / "model.safetensors")
    if (checkpoint, full.sbq.file_sha(norm_file), full.sbq.file_sha(tokenizer)) != (
            receipt["sha256"], receipt["normalization_sha256"], receipt["tokenizer_sha256"]):
        raise ValueError("Expected the frozen checkpoint, normalization and tokenizer")
    os.environ["FLASH_RT_PALIGEMMA_TOKENIZER"] = str(tokenizer)
    norm = json.loads(norm_file.read_text())["norm_stats"]["actions"]
    bounds = tuple(np.asarray(norm[key], dtype=np.float32)[:7] for key in ("q01", "q99"))
    prompt = str(data["instruction"][0])
    model = Pi05TorchFrontendRtx(weights, num_views=2, chunk_size=10, num_steps=10, cache_frames=1,
                               use_fp8=False, decoder_kernel="cublaslt", use_cuda_graph=False, fp8_layout="nk")
    model.set_prompt(prompt)
    return model, bounds, _prompt_token_ids(prompt, max_len=model.max_prompt_len), checkpoint


def launch_order(rep, index):
    return ARMS if (rep + index) % 2 == 0 else ARMS[::-1]


@torch.inference_mode()
def main():
    from flash_rt import flash_rt_kernels as fvk
    from flash_rt.core.cuda_buffer import CudaBuffer
    from torch.profiler import ProfilerActivity, profile

    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("run", "out", "model_root"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != "NVIDIA GeForce RTX 5090":
        raise ValueError("Expected one physical RTX 5090")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    sys.path.insert(0, os.environ["PI05_PLANES_ROOT"])
    parent = args.run.parent
    prior = parent / "20261128-pi05-mobiquant-skinny/arms/pi05/full-w4a4-v1"
    control = json.loads((prior / "graph-proof.json").read_text())
    previous = json.loads((prior / "actual-config.json").read_text())
    archived = json.loads((parent / "20261128-pi05-d2-uniform-w2/arms/pi05/paired-v1/installation.json").read_text())
    AllSkinnyBank.archived = {(row["name"], row["layer"]): row["planes_sha256"] for row in archived["banks"]}
    archive = args.run / "inputs/requests.npz"
    manifest = json.loads(archive.with_name("manifest.json").read_text())
    if full.sbq.file_sha(archive) != manifest["archive_sha256"] or manifest["archive_sha256"] != previous["fixture_sha256"]:
        raise ValueError("The frozen request archive differs")
    with np.load(archive, allow_pickle=False) as stored:
        data = dict(stored)
    model, bounds, ids, checkpoint = load_model(args.model_root, data)
    if checkpoint != previous["checkpoint_sha256"] or full.sbq.file_sha(Path(fvk.__file__)) != previous["baseline_kernel_sha256"]:
        raise ValueError("The frozen model or native kernel differs")
    stream = torch.cuda.Stream()
    torch.cuda.synchronize()
    bank = AllSkinnyBank(model.pipeline, fvk)
    runtime = full.FullPointerQuery(model, bank, stream, bounds)
    signature = tuple(("compute", None) for _ in range(10))
    baseline_calls = control["graphs"]["skinny"]["physical_projected_calls"]
    with torch.cuda.stream(stream):
        full.configure_vision(model)
        full.install(model, bank)
        model.pipeline.gemm = bank
        bank.dispatch = []
        baseline_style = full.prepare_styles(model, bank)
        style_dispatch = {ARMS[0]: bank.dispatch}
        bank.dispatch = None
        projection_shapes = bank.shapes_for(baseline_calls + baseline_style)
        candidates = bank.prepare_native(projection_shapes, stream.cuda_stream)
        tuning = tune(bank, runtime, projection_shapes, candidates)
        full.sbq.save(args.out / "tuning.json", tuning)
        style_owned = {ARMS[0]: {key: model.pipeline.bufs[key] for key in STYLE}}
        graphs, audits, dispatch = {}, {}, {}
        for label in ARMS:
            bank.mode = label
            if label == ARMS[1]:
                style_owned[label] = {key: CudaBuffer.device_empty(style_owned[ARMS[0]][key].nbytes // 2, np.uint16)
                                      for key in STYLE}
                model.pipeline.bufs.update(style_owned[label])
                bank.dispatch = []
                with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                    style = full.prepare_styles(model, bank)
                    stream.synchronize()
                style_dispatch[label], bank.dispatch = bank.dispatch, None
                if len(style) != 390 or sum("nvfp4_skinny" in e.key and "gemm_kernel" in e.key
                                           and e.count or 0 for e in prof.key_averages()) != 390:
                    raise ValueError("Expected all 390 precomputed projections on native skinny NVFP4")
                prof.export_chrome_trace(str(args.out / "precomputed-graphless-trace.json.gz"))
            runtime.feed(*full.frozen_request(data, 0))
            runtime.body(signature, set())
            runtime.read()
            runtime.feed(*full.frozen_request(data, 0))
            bank.dispatch = []
            graphs[label] = runtime.graph_for(label, signature, set())
            dispatch[label], bank.dispatch = bank.dispatch, None
            proof = runtime.capture_evidence[label]
            if (json.loads(json.dumps(proof["physical_projected_calls"])) != baseline_calls
                    or proof["executed_body_steps"] != list(range(10))
                    or sum(row[-1] is not None for row in dispatch[label]) != (919 if label == ARMS[1] else 360)):
                raise ValueError(f"Wrong runtime compute schedule in {label}")
            audits[label] = full.qualify(runtime, data, manifest, ids, graphs[label])
        if audits[ARMS[0]] != audits[ARMS[1]] or audits[ARMS[0]] != json.loads((prior / "inputs-read.json").read_text())["skinny"]:
            raise ValueError("Graph input buffers differ")
        for rep in range(4):
            for index in range(8):
                for label in launch_order(rep, index):
                    full.run_query(runtime, graphs[label], data, index)

        rows, actions = [], {label: {} for label in ARMS}
        for rep in range(manifest["repetitions"]):
            for index, meta in enumerate(manifest["observations"]):
                for order, label in enumerate(launch_order(rep, index)):
                    stream.synchronize()
                    start = time.perf_counter_ns()
                    action = full.run_query(runtime, graphs[label], data, index)
                    ms = (time.perf_counter_ns() - start) / 1e6
                    if action.shape != (10, 7) or not np.isfinite(action).all():
                        raise ValueError("Expected a finite 10x7 action")
                    key = f"r{rep}-q{index}"
                    rows.append(dict(variant=label, order=order, rep=rep, index=index, sequence=meta["sequence"],
                                     frame=meta["frame"], seed=meta["seed"], action=key, wall_ms=ms))
                    actions[label][key] = action
        profile_order = [dict(index=i, variant=label) for i in range(8) for label in launch_order(0, i)]
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for row in profile_order:
                full.run_query(runtime, graphs[row["variant"]], data, row["index"])
            stream.synchronize()
        prof.export_chrome_trace(str(args.out / "graph-trace.json.gz"))

    if (len(bank.evidence) != 331 or json.loads((prior / "weight-source-proof.json").read_text()) != bank.evidence):
        raise ValueError("Weight preparation differs from the earlier MoBiQuant W4A4 run")
    save = full.sbq.save
    save(args.out / "weight-source-proof.json", bank.evidence)
    save(args.out / "inputs-read.json", audits)
    save(args.out / "graph-proof.json", dict(capture=runtime.capture_evidence, dispatch=dispatch,
                                            style_dispatch=style_dispatch, profile_order=profile_order))
    config = dict(checkpoint_sha256=checkpoint, fixture_sha256=manifest["archive_sha256"], reuse=False,
                  activation_bits=4, weight_bits=4, device=torch.cuda.get_device_name(),
                  native_kernel_sha256=full.sbq.file_sha(Path(fvk.__file__)), pdl=False, ksplit_workspace_bytes=bank.parts.nbytes)
    save(args.out / "actual-config.json", config)
    save(args.out / "samples.json", rows)
    for label in ARMS:
        np.savez_compressed(args.out / f"actions-{label}.npz", **actions[label])
    status = {label: {f"p{p}_ms": float(np.percentile([row["wall_ms"] for row in rows if row["variant"] == label], p))
                      for p in (10, 50, 90, 95)} for label in ARMS}
    save(args.out / "status.json", dict(status="PASS", n_per_arm=len(rows) // 2, e2e=status))
    print(status, flush=True)


if __name__ == "__main__":
    main()
