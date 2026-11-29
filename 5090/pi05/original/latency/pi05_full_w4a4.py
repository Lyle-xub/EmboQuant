"""Time every Pi0.5 linear projection on native SM120 NVFP4 W4A4."""

import argparse
from collections import Counter
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

import pi05_sbq_v3 as sbq
from pi05_prefix_opt import frozen_request, qualify, run_query
from pi05_sbq_opt_v2 import joined_method, patch_method


VISION_HIDDEN = 4352


class FullPointerQuery(sbq.PointerQuery):
    def __init__(self, model, bank, stream, norm):
        from flash_rt.core.cuda_graph import CUDAGraph, _check

        self.model, self.pipe, self.bank = model, model.pipeline, bank
        self.stream, self.norm = stream, norm
        self.raw = ctypes.c_void_p(stream.cuda_stream)
        self.graph_class, self.check = CUDAGraph, _check
        self.output = torch.empty((10, 32), device="cuda", dtype=torch.bfloat16)
        self.graphs, self.capture_evidence = {}, {}


class NVFP4:
    def __init__(self, pipe, fvk):
        self.pipe, self.fvk = pipe, fvk
        self.bank, self.scratch, self.zeros = {}, {}, {}
        self.record = None
        self.copy_rows = pipe._cudart.cudaMemcpy2DAsync
        self.copy_rows.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
                                   ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p]
        self.copy_rows.restype = ctypes.c_int

    def pack(self, weight, name, layer=None):
        k, n = weight.shape
        padded_k = (k + 127) // 128 * 128
        dense = torch.nn.functional.pad(weight.T.contiguous(), (0, padded_k - k)).contiguous()
        code = torch.empty((n, padded_k // 2), device=weight.device, dtype=torch.uint8)
        sf = torch.zeros(self.fvk.nvfp4_sf_swizzled_bytes(n, padded_k), dtype=torch.uint8, device=weight.device)
        temp = torch.zeros(1, device=weight.device, dtype=torch.float32)
        scale = torch.empty_like(temp)
        self.fvk.bf16_weight_to_nvfp4_swizzled(dense.data_ptr(), code.data_ptr(), sf.data_ptr(), temp.data_ptr(),
                                               scale.data_ptr(), n, padded_k, torch.cuda.current_stream().cuda_stream)
        if n not in self.zeros:
            self.zeros[n] = torch.zeros(n, device=weight.device, dtype=torch.bfloat16)
        return name, layer, (k, n, padded_k), code, sf, scale

    def launch(self, site, activation, output, rows, stream):
        name, layer, (k, n, pk), code, sf, scale = site
        key = (rows, k)
        if key not in self.scratch:
            kwargs = dict(device=code.device)
            staged = torch.zeros((rows, pk), dtype=torch.bfloat16, **kwargs) if k != pk else None
            prepared = torch.empty((rows, pk // 2), dtype=torch.uint8, **kwargs)
            scales = torch.zeros(self.fvk.nvfp4_sf_swizzled_bytes(rows, pk), dtype=torch.uint8, **kwargs)
            self.scratch[key] = (staged, prepared, scales)
        staged, prepared, scales = self.scratch[key]
        if staged is not None:
            if self.copy_rows(staged.data_ptr(), 2 * pk, activation, 2 * k, 2 * k, rows, 3, ctypes.c_void_p(stream)):
                raise RuntimeError(f"Activation staging failed for {name}")
            activation = staged.data_ptr()
        self.fvk.quantize_bf16_to_nvfp4_swizzled_v2(
            activation, prepared.data_ptr(), scales.data_ptr(), rows, pk, stream)
        # Long-K, narrow-N down projections use the upstream Stream-K schedule.
        schedule = int(pk >= 4096 and n <= 2048 and rows >= 128)
        result = self.fvk.nvfp4_gemm_bias_res_bf16out(
            prepared.data_ptr(), code.data_ptr(), scales.data_ptr(), sf.data_ptr(),
            self.zeros[n].data_ptr(), 0, output, rows, n, pk, scale.data_ptr(), 0.0, schedule, stream)
        if result != 0:
            raise RuntimeError(f"W4A4 GEMM rejected {name}[{layer}], {rows}×{n}×{pk}: {result}")
        if self.record is not None:
            step = self.pipe._fp8_current_decoder_step if name.startswith("decoder_") else -1
            self.record.append((name, layer, step, 4, rows))

    def bf16_nn(self, activation, weight, output, rows, n, k, stream=0):
        site = self.bank[weight]
        if site[2][:2] != (k, n):
            raise ValueError((site[0], "shape", site[2], (k, n)))
        self.launch(site, activation, output, rows, stream)


def configure_vision(model, encoder_hook=None):
    from flash_rt.core.cuda_buffer import CudaBuffer

    pipe = model.pipeline
    bias = model._ckpt_bf16["vision_ffn_up_b"]
    bias = torch.nn.functional.pad(bias, (0, VISION_HIDDEN - bias.shape[-1])).contiguous()
    pipe._w4a4_vision_bias = bias
    pipe.weights["vision_ffn_up_b"] = [row.data_ptr() for row in bias]
    pipe.bufs["vision_hidden"] = CudaBuffer.device_empty(pipe.vision_seq * VISION_HIDDEN, np.uint16)
    for method in ("vision_encoder", "_vision_layer"):
        patch_method(pipe, method, lambda source: source, {"VIS_H": VISION_HIDDEN})
    def encoder(source):
        merged = joined_method(source, "encoder", "seq", "ENC_H", "ENC_D", "encoder_x_norm")
        return encoder_hook(merged) if encoder_hook is not None else merged

    patch_method(pipe, "_encoder_layer", encoder)
    patch_method(pipe, "_decoder_layer", lambda s: joined_method(s, "decoder", "ds", "DEC_H", "DEC_D", "x_normed_buf"))


def install(model, bank):
    W = model._ckpt_bf16
    for name, pointers in model.pipeline.weights.items():
        source = W.get(name)
        if not name.endswith("_w") or not isinstance(source, torch.Tensor) or name.endswith("_ffn_up_w") and (
            name.startswith("encoder_") or name.startswith("decoder_")
        ):
            continue
        if isinstance(pointers, list) and source.ndim == 3:
            sites = zip(range(len(pointers)), pointers, source.unbind(), strict=True)
        elif isinstance(pointers, int) and source.ndim >= 2:
            sites = [(None, pointers, source.flatten(0, -2))]
        else:
            continue
        for layer, pointer, weight in sites:
            label = name
            if name in ("encoder_ffn_gate_w", "decoder_ffn_gate_w"):
                weight = torch.cat((weight, W[name.replace("_gate_", "_up_")][layer]), dim=1)
                label = name.replace("_gate_", "_gate_up_")
            elif name == "vision_ffn_up_w":
                weight = torch.nn.functional.pad(weight, (0, VISION_HIDDEN - weight.shape[1]))
            elif name == "vision_ffn_down_w":
                weight = torch.nn.functional.pad(weight, (0, 0, 0, VISION_HIDDEN - weight.shape[0]))
            bank.bank[pointer] = bank.pack(weight, label, layer)
    torch.cuda.synchronize()


def prepare_styles(model, bank):
    W = model._ckpt_bf16
    stream = torch.cuda.current_stream().cuda_stream
    matrices = {}
    for key in ("decoder_time_mlp_in", "decoder_time_mlp_out", "decoder_final_norm_mod",
                "decoder_pre_attn_norm_mod", "decoder_pre_ffn_norm_mod"):
        source = W[key + "_w"]
        if source.ndim == 3:
            for layer, weight in enumerate(source):
                matrices[key, layer] = bank.pack(weight, key + "_w", layer)
        else:
            matrices[key, None] = bank.pack(source, key + "_w")

    def linear(key, value, layer=None):
        site = matrices[key, layer]
        out = value.new_empty((1, site[2][1]))
        bank.launch(site, value.data_ptr(), out.data_ptr(), 1, stream)
        bias = W[key + "_b"]
        return out + (bias if layer is None else bias[layer])

    records = []
    bank.record = records
    tables = {name: [] for name in ("time_emb", "style_attn", "style_ffn", "style_final")}
    for step in range(10):
        value = W["decoder_time_embeds"][step:step + 1]
        for suffix in ("in", "out"):
            value = torch.nn.functional.silu(linear(f"decoder_time_mlp_{suffix}", value).float()).bfloat16()
        tables["time_emb"].append(value.expand(10, -1))
        for name in ("attn", "ffn"):
            tables["style_" + name].append(torch.stack([
                linear(f"decoder_pre_{name}_norm_mod", value, i).expand(10, -1) for i in range(18)
            ]))
        tables["style_final"].append(linear("decoder_final_norm_mod", value).expand(10, -1))
    bank.record = None
    model.pipeline.weights["precomputed"] = {
        key: torch.stack(values).contiguous().view(torch.uint16).cpu().numpy() for key, values in tables.items()
    }
    model.pipeline._upload_precomputed_styles()
    return records


def smoke(bank):
    checked = []
    rng = torch.Generator(device="cuda").manual_seed(1204)
    stream = torch.cuda.current_stream().cuda_stream
    for rows, k, n in ((32, 512, 128), (10, 32, 1024), (1, 2048, 3072), (16, 588, 1152)):
        kw = dict(device="cuda", dtype=torch.bfloat16, generator=rng)
        x = torch.randn(rows, k, **kw) * .1
        w = torch.randn(k, n, **kw) * .1
        y = x.new_empty(rows, n)
        bank.launch(bank.pack(w, "smoke"), x.data_ptr(), y.data_ptr(), rows, stream)
        ref = x.float() @ w.float()
        cosine = float(torch.nn.functional.cosine_similarity(y.float().flatten(), ref.flatten(), dim=0))
        if not np.isfinite(cosine) or cosine < .95:
            raise ValueError(("Unexpected native NVFP4 operand layout", rows, k, n, cosine))
        checked.append(dict(rows=rows, k=k, n=n, cosine_vs_dense=cosine))
    return checked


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
        raise RuntimeError("Expected a physical RTX 5090")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    sys.path.append(str(args.model_root / "pi05/matched"))
    archive = args.run / "inputs/requests.npz"
    manifest = json.loads(archive.with_name("manifest.json").read_text())
    if sbq.file_sha(archive) != manifest["archive_sha256"]:
        raise ValueError("Frozen request archive differs")
    with np.load(archive, allow_pickle=False) as stored:
        data = dict(stored)
    weights = args.model_root / "downloads/pi05"
    receipt = json.loads((weights / "checkpoint-verification.json").read_text())
    checkpoint_sha = sbq.file_sha(weights / "model.safetensors")
    norm_file = args.model_root / "pi05/matched/norm_stats.json"
    tokenizer = weights / "paligemma_tokenizer.model"
    if (checkpoint_sha, sbq.file_sha(norm_file), sbq.file_sha(tokenizer)) != (
            receipt["sha256"], receipt["normalization_sha256"], receipt["tokenizer_sha256"]):
        raise ValueError("Source checkpoint, tokenizer or norm statistics differ")
    os.environ["FLASH_RT_PALIGEMMA_TOKENIZER"] = str(tokenizer)
    norm = json.loads(norm_file.read_text())["norm_stats"]["actions"]
    scale = tuple(np.asarray(norm[key], dtype=np.float32)[:7] for key in ("q01", "q99"))
    prompt = str(data["instruction"][0])
    model = Pi05TorchFrontendRtx(weights, num_views=2, chunk_size=10, num_steps=10, cache_frames=1,
                                use_fp8=False, decoder_kernel="cublaslt", use_cuda_graph=False, fp8_layout="nk")
    model.set_prompt(prompt)
    ids = _prompt_token_ids(prompt, max_len=model.max_prompt_len)
    bank = NVFP4(model.pipeline, fvk)
    stream = torch.cuda.Stream()
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.cuda.stream(stream):
        checks = smoke(bank)
        configure_vision(model)
        install(model, bank)
        style_calls = prepare_styles(model, bank)
        if len(style_calls) != 390 or set(call[3] for call in style_calls) != {4}:
            raise ValueError("Expected all time and style projections on NVFP4")
        model.pipeline.gemm = bank
        runtime = FullPointerQuery(model, bank, stream, scale)
        signature = tuple(("compute", None) for _ in range(10))
        runtime.feed(*frozen_request(data, 0))
        runtime.body(signature, set())
        runtime.read()
        runtime.feed(*frozen_request(data, 0))
        graph = runtime.graph_for("all_w4a4", signature, set())
        proof = runtime.capture_evidence["all_w4a4"]
        calls = proof["physical_projected_calls"]
        if len(calls) != 919 or set(call[3] for call in calls) != {4} or proof["executed_body_steps"] != list(range(10)):
            raise ValueError("Expected all 919 captured projections on NVFP4")
        audits = qualify(runtime, data, manifest, ids, graph)
        prepare_seconds = time.perf_counter() - start

        rows, actions = [], {}
        for rep in range(manifest["repetitions"]):
            for index, meta in enumerate(manifest["observations"]):
                torch.cuda.synchronize()
                begin = time.perf_counter_ns()
                action = run_query(runtime, graph, data, index)
                ms = (time.perf_counter_ns() - begin) / 1e6
                if action.shape != (10, 7) or not np.isfinite(action).all():
                    raise ValueError("Expected a finite action")
                key = f"r{rep}-q{index}"
                rows.append(dict(rep=rep, index=index, sequence=meta["sequence"], frame=meta["frame"],
                                 seed=meta["seed"], wall_ms=ms, action=key))
                actions[key] = action

        from torch.profiler import ProfilerActivity, profile
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for index in (0, 1):
                run_query(runtime, graph, data, index)
            torch.cuda.synchronize()
        prof.export_chrome_trace(str(args.out / "graph-trace.json.gz"))
        graph_launches = sum(e.count for e in prof.key_averages() if "GraphLaunch" in e.key)
        if graph_launches != 2:
            raise ValueError("Expected two profiled Graph replays")

    run_status = {f"p{q}_ms": float(np.percentile([row["wall_ms"] for row in rows], q)) for q in (10, 50, 90, 95)}
    source = Path(fvk.__file__).resolve().parents[1]
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    sbq.save(args.out / "actual-config.json", dict(
        checkpoint_sha256=checkpoint_sha, fixture_sha256=manifest["archive_sha256"], upstream_revision=revision,
        kernel_sha256=sbq.file_sha(Path(fvk.__file__)), pipeline_sha256=sbq.file_sha(Path(pipeline_file)),
        digits="NVFP4 E2M1 weights and inputs; UE4M3 block scales, 16 values per block",
        runtime="Dynamic activation packing + prepacked NVFP4 weights + native CUTLASS W4A4 matmul",
        accum="FP32", output="BF16", reuse_enabled=False, preparation_seconds=prepare_seconds,
    ))
    sbq.save(args.out / "graph-proof.json", dict(**proof, diagnostic_graph_launches=graph_launches,
                                                style_calls=style_calls, gemm_calls_by_stage=dict(Counter(
                                                    row[0].split("_")[0] for row in calls)), numerical_smoke=checks))
    sbq.save(args.out / "inputs-read.json", audits)
    sbq.save(args.out / "samples.json", rows)
    np.savez_compressed(args.out / "actions.npz", **actions)
    sbq.save(args.out / "status.json", dict(status="PASS", n=len(rows), **run_status))
    print(run_status, flush=True)


if __name__ == "__main__":
    main()
