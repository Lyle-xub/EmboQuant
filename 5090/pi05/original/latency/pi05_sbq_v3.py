"""Paired D1/D2 on the matched π0.5 Pi05Pipeline pointer frontend."""

import argparse
from collections import Counter
import ctypes
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from sbq_reuse import ResidualSchedule


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def install_matched_bank(model, routes):
    from planes import Planes
    from flash_rt.core.fragment_slice import catalog
    from flash_rt.core.padded_fragment_slice import PaddedFragmentSliceLinear
    from flash_rt.models.pi05.slice_gemm import NativeSliceGemm

    mapping = catalog(Path(os.environ["FLASHRT_FRAGMENT_CATALOG"]))[0]
    snapshots = {}
    started = time.perf_counter()

    def factory(weight, members):
        planes = Planes.encode(weight)
        snapshots[tuple(members)] = {
            name: digest(getattr(planes, name).contiguous().view(torch.uint8).cpu().numpy())
            for name in ("words", "scale", "zero")
        }
        k, m = weight.shape[1], weight.shape[0]
        key = ("pi05", (k + 127) // 128 * 128, (m + 63) // 64 * 64)
        bias = (torch.zeros(m, device=weight.device, dtype=torch.bfloat16)
                if key + (False,) not in mapping and key + (True,) in mapping else None)
        name = members[0]
        if name in routes["ae_projection_names"]:
            conditioned = any(part in name for part in ("_layernorm.", ".norm.dense", "time_mlp"))
            tokens = 1 if conditioned else 10
        else:
            pipe = model.pipeline
            tokens = pipe.vision_seq_enc if "vision_tower" in name or "multi_modal" in name else pipe.encoder_seq_len
        return PaddedFragmentSliceLinear.from_packed_planes(
            planes.words, planes.scale, planes.zero, planes.k, bias, model="pi05", rows=[tokens],
        ).prepare()

    bank = NativeSliceGemm(model, factory, routes, "mixed")
    model.pipeline.gemm = bank
    torch.cuda.synchronize()
    prepared = time.perf_counter() - started
    records = [{"name": projection.name, "layer": projection.layer, "members": projection.members,
                "k": projection.k, "n": projection.n, "backend": type(projection.bank).__name__,
                "planes_sha256": snapshots[projection.members]}
               for projection in bank.by_name.values()]
    return bank, records, prepared


class PointerQuery:
    def __init__(self, model, bank, stream, norm):
        from flash_rt.core.cuda_buffer import CudaBuffer
        from flash_rt.core.cuda_graph import CUDAGraph, _check
        from flash_rt.models.pi05.slice_residual import residual_library

        self.model = model
        self.pipe = model.pipeline
        self.bank = bank
        self.stream = stream
        self.raw = ctypes.c_void_p(stream.cuda_stream)
        self.norm = norm
        self.graph_class = CUDAGraph
        self.check = _check
        self.output = torch.empty((10, 32), device="cuda", dtype=torch.bfloat16)
        self.residual_lib = residual_library()
        self.width = 10 * 1024
        self.before = CudaBuffer.empty(self.width, np.uint16, managed=False)
        self.residuals = [CudaBuffer.empty(self.width, np.uint16, managed=False) for _ in range(10)]
        self.original_layer = self.pipe._decoder_layer
        self.graphs = {}
        self.capture_evidence = {}
        self.launches = Counter()

    def copy_ptr(self, dst, src, size, stream, operation):
        self.check(self.pipe._cudart.cudaMemcpyAsync(dst, src, size, 3, stream), operation)

    def feed(self, front, wrist, noise):
        self.model._fill_img_buf({"image": front, "wrist_image": wrist})
        self.model._copy_tensor_to_pipeline_buf_stream(
            self.model._img_buf, self.pipe.input_images_buf, self.stream.cuda_stream,
        )
        resident = torch.from_numpy(noise).to("cuda", dtype=torch.bfloat16)
        self.model._copy_tensor_to_pipeline_buf_stream(
            resident, self.pipe.input_noise_buf, self.stream.cuda_stream,
        )

    def input_witness(self, noise):
        images = torch.empty_like(self.model._img_buf)
        eps = torch.empty_like(self.output)
        for value, buffer in ((images, self.pipe.input_images_buf), (eps, self.pipe.input_noise_buf)):
            self.copy_ptr(ctypes.c_void_p(value.data_ptr()), buffer.ptr, value.nbytes, self.raw,
                          "audit actual SBQ input buffer")
        expected = torch.from_numpy(noise).to("cuda", dtype=torch.bfloat16)
        if not torch.equal(images, self.model._img_buf) or not torch.equal(eps, expected):
            raise ValueError("SBQ physical input differs from the staged decoded request")
        return dict(images_bf16_sha256=digest(images.view(torch.uint16).cpu().numpy()),
                    noise_bf16_sha256=digest(eps.view(torch.uint16).cpu().numpy()))

    def body(self, signature, needed):
        if not needed and all(route == "compute" for route, _ in signature):
            self.pipe.run_pipeline(stream=self.stream.cuda_stream)
            return

        def layer(i, step, enc_seq, ds, skip_c1, stream):
            route, source = signature[step]
            ptr = self.pipe.bufs["decoder_x"].ptr
            if route != "compute":
                if i == 0:
                    self.pipe.fvk.residual_add(ptr.value, self.residuals[source].ptr.value, self.width, stream=stream)
                return
            if step in needed and i == 0:
                self.copy_ptr(self.before.ptr, ptr, self.width * 2, ctypes.c_void_p(stream),
                              "save measured stack input")
            self.original_layer(i, step, enc_seq, ds, skip_c1, stream)
            if step in needed and i == 17:
                self.check(self.residual_lib.flashrt_stack_delta(
                    ptr, self.before.ptr, self.residuals[step].ptr, self.width, ctypes.c_void_p(stream),
                ), "publish computed stack residual")

        self.pipe._decoder_layer = layer
        try:
            self.pipe.run_pipeline(stream=self.stream.cuda_stream)
        finally:
            self.pipe._decoder_layer = self.original_layer

    def graph_for(self, key, signature, needed):
        graph = self.graphs.get(key)
        if graph is not None:
            return graph
        graph = self.graph_class()
        calls = []
        self.bank.record = calls
        self.stream.synchronize()
        started = time.perf_counter()
        try:
            graph.begin_capture(self.raw)
            self.body(signature, needed)
            graph.end_capture(self.raw)
        finally:
            self.bank.record = None
        elapsed = time.perf_counter() - started
        nodes = ctypes.c_size_t()
        self.check(self.pipe._cudart.cudaGraphGetNodes(graph._graph, None, ctypes.byref(nodes)),
                   "read SBQ Graph nodes")
        if not graph.captured or nodes.value < 1:
            raise ValueError("Empty SBQ full-query Graph")
        decoder_blocks = {step for name, _, step, _, _ in calls if name == "decoder_attn_qkv_w"}
        if decoder_blocks != {i for i, (route, _) in enumerate(signature) if route == "compute"}:
            raise ValueError(("SBQ Graph dispatch did not match actual compute routes", decoder_blocks, signature))
        static_prefix = {name for name, _, _, _, _ in calls}
        if not {"vision_attn_qkv_w", "encoder_attn_qkv_w"}.issubset(static_prefix):
            raise ValueError("SBQ Graph missed visual or language prefix projections")
        self.graphs[key] = graph
        self.capture_evidence[key] = dict(nodes=nodes.value, capture_seconds=elapsed,
                                          physical_projected_calls=calls, executed_body_steps=sorted(decoder_blocks))
        return graph

    def read(self):
        from common.inputs import normalized_cpu_action

        self.copy_ptr(ctypes.c_void_p(self.output.data_ptr()), self.pipe.input_noise_buf.ptr,
                      self.output.nbytes, self.raw, "read SBQ full action")
        raw = self.output.float().cpu().numpy()
        if raw.shape != (10, 32):
            raise ValueError(raw.shape)
        return normalized_cpu_action(raw, self.norm)[1]


def setup(args, data, metadata):
    from flash_rt.frontends.torch.pi05_rtx import Pi05TorchFrontendRtx, _prompt_token_ids

    weights = args.model_root / "downloads/pi05"
    receipt = json.loads((weights / "checkpoint-verification.json").read_text())
    checkpoint_sha = file_sha(weights / "model.safetensors")
    norm_file = args.model_root / "pi05/matched/norm_stats.json"
    tokenizer = weights / "paligemma_tokenizer.model"
    if (receipt["sha256"], receipt["normalization_sha256"], receipt["tokenizer_sha256"]) != (
        checkpoint_sha, file_sha(norm_file), file_sha(tokenizer)
    ):
        raise ValueError("Unverified source checkpoint, normalizer, or tokenizer")
    os.environ["FLASH_RT_PALIGEMMA_TOKENIZER"] = str(tokenizer)
    norm_stats = json.loads(norm_file.read_text())["norm_stats"]["actions"]
    scale = tuple(np.asarray(norm_stats[key], dtype=np.float32)[:7] for key in ("q01", "q99"))
    paths = args.model_root / "pi05/matched/mixed_precision_map.json"
    routes = json.loads(paths.read_text())
    widths = routes["ae_step_bits"]
    if widths != [8, 6, 4, 2, 2, 2, 4, 4, 6, 8]:
        raise ValueError(("Unexpected matched A16 step widths", widths))
    prompt = str(data["instruction"][0])
    if set(data["instruction"]) != {prompt}:
        raise ValueError("This frozen cohort expects one shared prompt")
    start = time.perf_counter()
    model = Pi05TorchFrontendRtx(weights, num_views=2, chunk_size=10, num_steps=10, cache_frames=1,
                                 use_fp8=False, decoder_kernel="cublaslt", use_cuda_graph=False, fp8_layout="nk")
    model.set_prompt(prompt)
    ids = _prompt_token_ids(prompt, max_len=model.max_prompt_len)
    pipe = model.pipeline
    if type(pipe).__name__ != "Pi05Pipeline" or pipe.use_fp8 or (
        pipe.input_images_buf.nbytes, pipe.input_noise_buf.nbytes
    ) != (2 * 224 * 224 * 3 * 2, 10 * 32 * 2):
        raise ValueError("Matched Pi05Pipeline did not realize the required shape")
    load_s = time.perf_counter() - start
    stream = torch.cuda.Stream()
    torch.cuda.synchronize()
    with torch.cuda.stream(stream):
        first = dict(image=data["front224"][0], wrist_image=data["wrist224"][0])
        model._fill_img_buf(first)
        model._copy_tensor_to_pipeline_buf_stream(model._img_buf, pipe.input_images_buf, stream.cuda_stream)
        resident = torch.from_numpy(data["noise_pi05"][0]).to("cuda", dtype=torch.bfloat16)
        model._copy_tensor_to_pipeline_buf_stream(resident, pipe.input_noise_buf, stream.cuda_stream)
        tune = time.perf_counter()
        pipe.run_pipeline(stream=stream.cuda_stream)
        stream.synchronize()
        pipe.autotune_gemms()
        torch.cuda.synchronize()
        tune_s = time.perf_counter() - tune
        bank, banks, prepare_s = install_matched_bank(model, routes)
        style = time.perf_counter()
        style_calls = []
        bank.record = style_calls
        bank.prepare_styles()
        bank.record = None
        stream.synchronize()
        style_s = time.perf_counter() - style
        kernel = Path(os.environ["FLASHRT_FRAGMENT_CATALOG"])
        model_source = Path(sys.modules[type(pipe).__module__].__file__)
        source = {name: sys.modules[name].__file__ for name in ("flash_rt.models.pi05.slice_gemm",
                                                               "flash_rt.core.padded_fragment_slice")}
        save(args.out / "installation.json", dict(
            frontend="SBQ", pipeline_class=f"{type(pipe).__module__}.{type(pipe).__name__}",
            native_pointer_pipeline_path=str(model_source), native_pointer_pipeline_sha256=file_sha(model_source),
            frontend_sources={name: dict(path=path, sha256=file_sha(Path(path))) for name, path in source.items()},
            physical_sites=["vision_encoder", "transformer_encoder", "transformer_decoder"],
            geometry=dict(visual_tokens=pipe.vision_seq_enc, prefix_tokens=pipe.encoder_seq_len, action=[10, 32]),
            frozen_requests_sha256=metadata["archive_sha256"], checkpoint_sha256=checkpoint_sha,
            route_table_sha256=file_sha(paths), fragment_catalog_sha256=file_sha(kernel), banks=banks,
            weights=dict(group_size=128, operand_dtype="BF16", accumulation_dtype="FP32"),
            bitwidths=widths, vlm_widths=routes["vlm_bits"], style_calls=style_calls, prompt_ids=ids,
            model_load_seconds=load_s, autotune_seconds=tune_s,
            pack_prepare_seconds=prepare_s, style_precompute_seconds=style_s,
        ))
        runtime = PointerQuery(model, bank, stream, scale)
        runtime.feed(data["front224"][0], data["wrist224"][0], data["noise_pi05"][0])
        # Prime the packed GEMMs through the matched pointer body before
        # capture. This action is an independent reuse-off parity check.
        runtime.pipe.run_pipeline(stream=stream.cuda_stream)
        runtime.d2_reference = runtime.read().copy()
        runtime.feed(data["front224"][0], data["wrist224"][0], data["noise_pi05"][0])
        runtime.pipe.run_pipeline(stream=stream.cuda_stream)
        runtime.d2_reference_repeat = runtime.read().copy()
        return runtime, widths, ids


def measure(args, runtime, data, metadata, widths, ids, arm):
    enabled = arm == "D1"
    router = ResidualSchedule(widths, range(6), (24, 24))
    out = args.out / arm
    out.mkdir(exist_ok=False)
    evidence = []
    parity = {}

    def query(index, rep, audit=False, timed=False):
        meta = metadata["observations"][index]
        front, wrist, noise, state = (data[name][index] for name in ("front224", "wrist224", "noise_pi05", "state"))
        signature, events, distances, needed, pending = router.begin(enabled, rep, index, meta, (front, wrist), state)
        value = json.dumps([enabled, signature, sorted(needed)], separators=(",", ":"))
        key = hashlib.sha256(value.encode()).hexdigest()[:16]
        if timed and key not in runtime.graphs:
            raise ValueError("Timed request did not hit a warmed SBQ Graph")
        runtime.feed(front, wrist, noise)
        graph = runtime.graph_for(key, signature, needed)
        if audit:
            source = {name: digest(data[name][index]) for name in ("front224", "wrist224", "noise_pi05", "state")}
            source["instruction_utf8"] = hashlib.sha256(str(data["instruction"][index]).encode()).hexdigest()
            if any(meta["sha256"][field] != value for field, value in source.items()):
                raise ValueError("Actual SBQ source payload differs from the frozen record")
            evidence.append(dict(index=index, source_sha256=source, prompt_token_ids=ids, graph_key=key,
                                 **runtime.input_witness(noise)))
        graph.replay(runtime.raw)
        runtime.launches[key] += 1
        action = runtime.read()
        if audit and not enabled and index == 0:
            parity["graph_vs_eager_max_abs"] = float(np.abs(action - runtime.d2_reference).max())
            parity["eager_repeat_max_abs"] = float(np.abs(runtime.d2_reference_repeat - runtime.d2_reference).max())
        router.commit(pending)
        if action.shape != (10, 7) or not np.isfinite(action).all():
            raise ValueError((index, "invalid SBQ result", action.shape))
        return action, dict(graph_key=key, graph_replays=1, observation_distance=distances,
                            step_bits=widths, routes=[event["route"] for event in events], step_events=events,
                            step_hits=sum(event["route"] == "step" for event in events),
                            chunk_hits=sum(event["route"] == "chunk" for event in events))

    with torch.cuda.stream(runtime.stream):
        start = time.perf_counter()
        before_keys = set(runtime.graphs)
        for index in range(len(metadata["observations"])):
            query(index, -2, audit=True)
        for index in range(len(metadata["observations"])):
            query(index, -1)
        warm_s = time.perf_counter() - start
        keys = set(runtime.graphs) - before_keys
        captures = {key: runtime.capture_evidence[key] for key in sorted(keys)}
        rows, actions = [], {}
        start_launches = sum(runtime.launches.values())
        for rep in range(metadata["repetitions"]):
            for index, meta in enumerate(metadata["observations"]):
                torch.cuda.synchronize()
                start = time.perf_counter_ns()
                action, proof = query(index, rep, timed=True)
                wall_ms = (time.perf_counter_ns() - start) / 1e6
                name = f"r{rep}-q{index}"
                actions[name] = action.copy()
                rows.append(dict(rep=rep, index=index, sequence=meta["sequence"], frame=meta["frame"],
                                 seed=meta["seed"], wall_ms=wall_ms, action=name, **proof))
        timed_launches = sum(runtime.launches.values()) - start_launches
        from torch.profiler import profile, ProfilerActivity

        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for index in (0, 1):
                query(index, -3, timed=True)
            torch.cuda.synchronize()
        prof.export_chrome_trace(str(out / "graph-trace.json.gz"))
        real_launches = sum(event.count for event in prof.key_averages() if "GraphLaunch" in event.key)
    hits = {field: sum(row[field] for row in rows) for field in ("step_hits", "chunk_hits")}
    if (all(hits.values()) if enabled else not any(hits.values())) is False or (
        timed_launches != len(rows) or real_launches != 2
    ):
        raise ValueError(("SBQ replay/reuse qualification failed", arm, hits, timed_launches, real_launches))
    capture_s = sum(item["capture_seconds"] for item in captures.values())
    save(out / "samples.json", rows)
    save(out / "inputs-read.json", evidence)
    save(out / "graph-proof.json", dict(route_graphs=captures, measured_graph_replays=timed_launches,
                                        profiler_graph_launch_calls=real_launches))
    np.savez_compressed(out / "actions.npz", **actions)
    save(out / "config.json", dict(
        status="PASS", model="pi05", arm=arm, frontend="SBQ", implementation="Matched native Pi05Pipeline",
        pipeline_sha256=file_sha(Path(sys.modules[type(runtime.pipe).__module__].__file__)),
        shared_installation_sha256=file_sha(args.out / "installation.json"),
        capture_scope="one FlashRT pointer Graph from vision through prefix and 10 denoising steps",
        graph_capture_seconds=capture_s, warmup_and_input_audit_seconds=warm_s - capture_s,
        reuse_enabled=enabled, internal_shape=[10, 32], steps=10, action_shape=[10, 7],
        d2_graph_captures_unmodified_pointer_body=None if enabled else True,
        d2_original_pointer_body_check=parity,
        step_bits=widths, timed_graph_replays=timed_launches, **hits,
    ))
    print(arm, "PASS", len(rows), "P50", float(np.median([row["wall_ms"] for row in rows])), hits, flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("model_root", type=Path)
    args = parser.parse_args()
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != "NVIDIA GeForce RTX 5090":
        raise RuntimeError("Expected a single physical RTX 5090")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    sys.path.append(str(args.model_root / "pi05/matched"))
    archive = args.run / "inputs/requests.npz"
    metadata = json.loads(archive.with_name("manifest.json").read_text())
    if file_sha(archive) != metadata["archive_sha256"]:
        raise ValueError("Frozen request archive differs")
    with np.load(archive, allow_pickle=False) as stored:
        data = dict(stored)
    runtime, widths, prompt_ids = setup(args, data, metadata)
    for arm in ("D2", "D1"):
        measure(args, runtime, data, metadata, widths, prompt_ids, arm)


if __name__ == "__main__":
    main()
