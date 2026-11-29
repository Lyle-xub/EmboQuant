"""Pair the original full W4A4 Graph with two FlashRT skinny decoder projections."""

import argparse
from collections import Counter
import ctypes
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
import triton
import triton.language as tl

import pi05_full_w4a4 as full
from pi05_full_w4a4 import frozen_request, qualify, run_query, sbq


ARMS = ("cutlass", "skinny")
TARGETS = {"decoder_attn_o_w": (6, 2048, 8), "decoder_ffn_down_w": (5, 4096, 4)}
PACK_SYMBOL = "_ZN8flash_rt12nvfp4_skinny11pack_weightEPKhS2_PhS3_iiP11CUstream_st"
GEMM_SYMBOL = "_ZN8flash_rt12nvfp4_skinny4gemmEPKvS2_S2_S2_PfiiiibP11CUstream_st"


@triton.jit
def unswizzle_scales(src, dst, elements: tl.constexpr, blocks: tl.constexpr, tile: tl.constexpr):
    i = tl.program_id(0) * tile + tl.arange(0, tile)
    row = i // blocks
    col = i % blocks
    ri = row % 128
    offset = (row // 128 * (blocks // 4) + col // 4) * 512 + ri % 32 * 16 + ri // 32 * 4 + col % 4
    tl.store(dst + i, tl.load(src + offset, i < elements, 0), i < elements)


@triton.jit
def sum_partials_to_bf16(parts, alpha, output_address, elements: tl.constexpr, splits: tl.constexpr, tile: tl.constexpr):
    i = tl.program_id(0) * tile + tl.arange(0, tile)
    acc = tl.full((tile,), 0, tl.float32)
    for split in tl.static_range(splits):
        acc += tl.load(parts + split * elements + i, i < elements, 0)
    output = output_address.to(tl.pointer_type(tl.bfloat16))
    tl.store(output + i, (acc * tl.load(alpha)).to(tl.bfloat16), i < elements)


def linear_scales(src, dst, rows, k):
    blocks = k // 16
    elements = rows * blocks
    unswizzle_scales[(triton.cdiv(elements, 128),)](src, dst, elements, blocks, 128, num_warps=4)


class SkinnyBank(full.NVFP4):
    def __init__(self, pipe, fvk):
        super().__init__(pipe, fvk)
        p, i = ctypes.c_void_p, ctypes.c_int
        # Use the extension already loaded by the CUTLASS arm. The skinny C++
        # entry points are exported independently of the optional Python API.
        self.lib = ctypes.CDLL(fvk.__file__)
        self.pack_layout = getattr(self.lib, PACK_SYMBOL)
        self.pack_layout.argtypes = [p, p, p, p, i, i, p]
        self.matmul = getattr(self.lib, GEMM_SYMBOL)
        self.matmul.argtypes = [p, p, p, p, p, i, i, i, i, ctypes.c_bool, p]
        self.enabled = False
        self.special = {}

    @staticmethod
    def check_native(status, operation):
        if status:
            raise RuntimeError(f"{operation} returned CUDA status {status}")

    def prepare(self, stream):
        # One scratch set per shape, shared by sequential non-PDL launches on the same stream.
        scratch = {}
        for name, layer, (k, n, pk), code, scales, alpha in self.bank.values():
            if name not in TARGETS:
                continue
            cfg, expected_k, splits = TARGETS[name]
            if (k, n, pk) != (expected_k, 1024, expected_k):
                raise ValueError(f"Unexpected shape for {name}: {(k, n, pk)}")
            kw = dict(device=code.device, dtype=torch.uint8)
            if name not in scratch:
                scratch[name] = (torch.empty((10, k // 2), **kw),
                                 torch.zeros(self.fvk.nvfp4_sf_swizzled_bytes(10, k), **kw),
                                 torch.empty((10, k // 16), **kw),
                                 torch.empty((splits, 10, n), device=code.device, dtype=torch.float32))
            flat_sf = torch.empty((n, k // 16), **kw)
            repacked_sf = torch.empty_like(flat_sf)
            repacked = torch.empty_like(code)
            linear_scales(scales, flat_sf, n, k)
            self.check_native(self.pack_layout(code.data_ptr(), flat_sf.data_ptr(), repacked.data_ptr(),
                                              repacked_sf.data_ptr(), n, k, stream), "skinny weight layout")
            self.special[name, layer] = cfg, repacked, repacked_sf, scratch[name]
        if Counter(name for name, _ in self.special) != {key: 18 for key in TARGETS}:
            raise ValueError("Missing skinny decoder weights")

    def launch(self, site, activation, output, rows, stream):
        name, layer, (k, n, _), _, _, alpha = site
        if not self.enabled or name not in TARGETS:
            return super().launch(site, activation, output, rows, stream)
        if rows != 10:
            raise ValueError(f"Unexpected skinny action row count {rows}")
        cfg, code, sf, (prepared, swizzled, flat_sf, parts) = self.special[name, layer]
        self.fvk.quantize_bf16_to_nvfp4_swizzled_v2(
            activation, prepared.data_ptr(), swizzled.data_ptr(), rows, k, stream)
        linear_scales(swizzled, flat_sf, rows, k)
        self.check_native(self.matmul(prepared.data_ptr(), flat_sf.data_ptr(), code.data_ptr(), sf.data_ptr(),
                                     parts.data_ptr(), rows, n, k, cfg, False, stream), "skinny GEMM")
        elements = rows * n
        sum_partials_to_bf16[(triton.cdiv(elements, 256),)](
            parts, alpha, output, elements, parts.shape[0], 256, num_warps=4, enable_fp_fusion=False)
        if self.record is not None:
            self.record.append((name, layer, self.pipe._fp8_current_decoder_step, 4, rows))


def verify_target_outputs(bank, stream):
    rng = torch.Generator(device="cuda").manual_seed(783)
    verified = []
    for site in bank.bank.values():
        name, layer, (k, n, _), code, _, _ = site
        if name not in TARGETS:
            continue
        x = torch.randn((10, k), device=code.device, dtype=torch.bfloat16, generator=rng)
        base = x.new_empty((10, n))
        skinny = torch.empty_like(base)
        bank.enabled = False
        bank.launch(site, x.data_ptr(), base.data_ptr(), 10, stream)
        bank.enabled = True
        bank.launch(site, x.data_ptr(), skinny.data_ptr(), 10, stream)
        a, b = base.float().flatten(), skinny.float().flatten()
        cosine = float(torch.nn.functional.cosine_similarity(a, b, dim=0))
        mae = float((a - b).abs().mean())
        if not np.isfinite(cosine) or cosine < .99999 or mae > .001 * float(a.abs().mean()):
            raise ValueError((name, layer, "CUTLASS parity", cosine, mae))
        verified.append(dict(name=name, layer=layer, cosine=cosine, mae=mae,
                             max_abs=float((a - b).abs().max()), differing=int(torch.count_nonzero(a != b))))
    bank.enabled = False
    return verified


def paired_order(rep, index):
    return ARMS if (rep + index) % 2 == 0 else ARMS[::-1]


@torch.inference_mode()
def main():
    from flash_rt import flash_rt_kernels as fvk
    from flash_rt.frontends.torch.pi05_rtx import Pi05TorchFrontendRtx, _prompt_token_ids
    from flash_rt.models.pi05.pipeline_rtx import __file__ as pipeline_file

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "out", "model_root"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != "NVIDIA GeForce RTX 5090":
        raise ValueError("Expected one physical RTX 5090")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    sys.path.append(str(args.model_root / "pi05/matched"))
    archive = args.run / "inputs/requests.npz"
    manifest = json.loads(archive.with_name("manifest.json").read_text())
    fixture_sha = sbq.file_sha(archive)
    if fixture_sha != manifest["archive_sha256"]:
        raise ValueError("Frozen archive hash differs")
    with np.load(archive, allow_pickle=False) as stored:
        data = dict(stored)
    weights = args.model_root / "downloads/pi05"
    receipt = json.loads((weights / "checkpoint-verification.json").read_text())
    norm_file = args.model_root / "pi05/matched/norm_stats.json"
    tokenizer = weights / "paligemma_tokenizer.model"
    checkpoint_sha = sbq.file_sha(weights / "model.safetensors")
    if (checkpoint_sha, sbq.file_sha(norm_file), sbq.file_sha(tokenizer)) != (
            receipt["sha256"], receipt["normalization_sha256"], receipt["tokenizer_sha256"]):
        raise ValueError("Frozen model files differ")
    os.environ["FLASH_RT_PALIGEMMA_TOKENIZER"] = str(tokenizer)
    norm = json.loads(norm_file.read_text())["norm_stats"]["actions"]
    scale = tuple(np.asarray(norm[key], dtype=np.float32)[:7] for key in ("q01", "q99"))
    prompt = str(data["instruction"][0])
    model = Pi05TorchFrontendRtx(weights, num_views=2, chunk_size=10, num_steps=10, cache_frames=1,
                               use_fp8=False, decoder_kernel="cublaslt", use_cuda_graph=False, fp8_layout="nk")
    model.set_prompt(prompt)
    ids = _prompt_token_ids(prompt, max_len=model.max_prompt_len)
    bank = SkinnyBank(model.pipeline, fvk)
    stream = torch.cuda.Stream()
    torch.cuda.synchronize()
    model.pipeline.gemm = bank
    runtime = full.FullPointerQuery(model, bank, stream, scale)
    signature = tuple(("compute", None) for _ in range(10))

    with torch.cuda.stream(stream):
        full.configure_vision(model)
        full.install(model, bank)
        bank.prepare(stream.cuda_stream)
        parity = verify_target_outputs(bank, stream.cuda_stream)
        style = full.prepare_styles(model, bank)
        if len(style) != 390 or {row[3] for row in style} != {4}:
            raise ValueError("Expected 390 W4A4 time and modulation projections")
        graphs, proof, inputs = {}, {}, {}
        for label in ARMS:
            bank.enabled = label == "skinny"
            runtime.feed(*frozen_request(data, 0))
            runtime.body(signature, set())
            runtime.read()
            runtime.feed(*frozen_request(data, 0))
            graphs[label] = runtime.graph_for(label, signature, set())
            proof[label] = runtime.capture_evidence[label]
            inputs[label] = qualify(runtime, data, manifest, ids, graphs[label])
        calls = proof["cutlass"]["physical_projected_calls"]
        if (inputs["cutlass"] != inputs["skinny"] or len(calls) != 919 or {row[3] for row in calls} != {4}
                or calls != proof["skinny"]["physical_projected_calls"]
                or any(arm["executed_body_steps"] != list(range(10)) for arm in proof.values())
                or Counter(row[0] for row in calls if row[0] in TARGETS) != {key: 180 for key in TARGETS}):
            raise ValueError("Failed to pair all W4A4 projection calls, inputs, or denoising steps")

        for warmup in range(4):
            for index in range(8):
                for label in paired_order(warmup, index):
                    run_query(runtime, graphs[label], data, index)
        rows, actions = [], {label: {} for label in ARMS}
        for rep in range(manifest["repetitions"]):
            for index, meta in enumerate(manifest["observations"]):
                for order, label in enumerate(paired_order(rep, index)):
                    torch.cuda.synchronize()
                    begin = time.perf_counter_ns()
                    action = run_query(runtime, graphs[label], data, index)
                    ms = (time.perf_counter_ns() - begin) / 1e6
                    if action.shape != (10, 7) or not np.isfinite(action).all():
                        raise ValueError("Expected finite CPU actions of shape 10x7")
                    key = f"r{rep}-q{index}"
                    rows.append(dict(variant=label, order=order, rep=rep, index=index, sequence=meta["sequence"],
                                     frame=meta["frame"], seed=meta["seed"], wall_ms=ms, action=key))
                    actions[label][key] = action

        from torch.profiler import ProfilerActivity, profile
        profile_order = [dict(index=index, variant=label) for index in range(8) for label in paired_order(0, index)]
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for sample in profile_order:
                run_query(runtime, graphs[sample["variant"]], data, sample["index"])
            torch.cuda.synchronize()
        prof.export_chrome_trace(str(args.out / "graph-trace.json.gz"))
        if sum(e.count for e in prof.key_averages() if "GraphLaunch" in e.key) != len(profile_order):
            raise ValueError("Missing profiled Graph launches")

    sbq.save(args.out / "inputs-read.json", inputs)
    sbq.save(args.out / "graph-proof.json", dict(graphs=proof, style_calls=style, profile_order=profile_order))
    sbq.save(args.out / "target-parity.json", parity)
    sbq.save(args.out / "actual-config.json", dict(
        device=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda,
        checkpoint_sha256=checkpoint_sha, fixture_sha256=fixture_sha, reuse_enabled=False,
        baseline_kernel_sha256=sbq.file_sha(Path(fvk.__file__)), pipeline_sha256=sbq.file_sha(Path(pipeline_file)),
        skinny_symbols=dict(gemm=GEMM_SYMBOL, pack=PACK_SYMBOL), triton_version=triton.__version__,
        skinny_configs=TARGETS, skinny_pdl=False,
        activation_quantization="unchanged CUTLASS A4 packing, scales permuted for skinny layout",
        weight_quantization="same encoded W4 and scales, repacked offline into upstream fragment-major layout",
        skinny_output="FP32 partials summed and scaled, BF16 output with original following kernels"))
    sbq.save(args.out / "samples.json", rows)
    for label in ARMS:
        np.savez_compressed(args.out / f"actions-{label}.npz", **actions[label])
    summary = {label: {f"p{q}_ms": float(np.percentile([row["wall_ms"] for row in rows if row["variant"] == label], q))
                       for q in (10, 50, 90, 95)} for label in ARMS}
    sbq.save(args.out / "status.json", dict(status="PASS", n_per_arm=len(rows) // 2, e2e=summary))
    print(summary, flush=True)


if __name__ == "__main__":
    main()
