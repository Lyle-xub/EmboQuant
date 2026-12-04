"""Frozen-query pixel parity and a real serial/dual-stream CogACT graph comparison."""

import os

import numpy as np
from PIL import Image
import pytest
import torch

from emboquant.attention import resize_normalize_into
from emboquant.checkpoint import audit_slice_banks
from emboquant.graph_runtime import FlatGraphRunner
from emboquant.models import create_adapter, load_libero_queries
from emboquant.models.cogact_adapter import _cogact_pixels_into, _pil_bicubic_coefficients
from emboquant.slice_bank import resolve_weight_file
from model_fixtures import adapter_config, model_assets


def observations(model):
    return load_libero_queries(model_assets(model).path("request_manifest"), model)[:8]


def test_pi05_raw_pixel_normalization():
    pixels = torch.empty((2, 224, 224, 3), dtype=torch.uint8, device="cuda")
    out = torch.empty((2, 3, 224, 224), dtype=torch.bfloat16, device="cuda")
    graph = FlatGraphRunner().capture(lambda: resize_normalize_into(pixels, out, mode="bilinear"))
    for query in observations("pi05"):
        batch = np.stack((query.front224, query.wrist224))
        pixels.copy_(torch.from_numpy(batch))
        graph.replay()
        ref = torch.from_numpy(batch.transpose(0, 3, 1, 2).astype(np.float32) / 127.5 - 1).bfloat16()
        torch.testing.assert_close(out.cpu(), ref, atol=0, rtol=0)


def test_pi05_bf16_patch_cosine_on_frozen_views():
    from safetensors import safe_open
    import torch.nn.functional as F

    root = model_assets("pi05").path("checkpoint")
    stem = "paligemma_with_expert.paligemma.model.vision_tower.vision_model.embeddings.patch_embedding"
    params = []
    for suffix in ("weight", "bias"):
        key = f"{stem}.{suffix}"
        with safe_open(str(resolve_weight_file(root, key)), framework="pt", device="cpu") as source:
            params.append(source.get_tensor(key).to(device="cuda", dtype=torch.bfloat16))
    w, b = params
    for query in observations("pi05"):
        pixels = torch.from_numpy(np.stack((query.front224, query.wrist224))).cuda()
        out = torch.empty((2, 3, 224, 224), dtype=torch.bfloat16, device="cuda")
        resize_normalize_into(pixels, out, mode="bilinear")
        native_pixels = pixels.permute(0, 3, 1, 2).float() / 127.5 - 1
        native = F.conv2d(native_pixels, w.float(), b.float(), stride=14)
        actual = F.conv2d(out, w, b, stride=14)
        cosine = F.cosine_similarity(native.flatten(1), actual.float().flatten(1), dim=1)
        assert cosine.min().item() > 0.9999


def test_cogact_gpu_pixels_match_pil():
    pixels = torch.empty((256, 256, 3), dtype=torch.uint8, device="cuda")
    coeffs = torch.from_numpy(_pil_bicubic_coefficients()).cuda()
    dino, siglip = [torch.empty((1, 3, 224, 224), dtype=torch.bfloat16, device="cuda") for _ in range(2)]
    graph = FlatGraphRunner().capture(lambda: _cogact_pixels_into(pixels, coeffs, dino, siglip))
    mean = torch.tensor([.485, .456, .406]).view(1, 3, 1, 1)
    std = torch.tensor([.229, .224, .225]).view_as(mean)
    for query in observations("cogact"):
        pixels.copy_(torch.from_numpy(query.front))
        graph.replay()
        resized = Image.fromarray(query.front).resize((224, 224), Image.Resampling.BICUBIC)
        ref = torch.from_numpy(np.array(resized)).permute(2, 0, 1)[None].float() / 255
        torch.testing.assert_close(dino.cpu(), ((ref - mean) / std).bfloat16(), atol=0, rtol=0)
        torch.testing.assert_close(siglip.cpu(), ((ref - .5) / .5).bfloat16(), atol=0, rtol=0)


def test_captured_fork_join_dependencies():
    main, side = torch.cuda.current_stream(), torch.cuda.Stream()
    source = torch.arange(64, device="cuda")
    ready, left, right, result = [torch.empty_like(source) for _ in range(4)]
    fork, join = torch.cuda.Event(), torch.cuda.Event()

    def work():
        current = torch.cuda.current_stream()
        torch.add(source, 1, out=ready)
        fork.record(current)
        side.wait_event(fork)
        torch.mul(ready, 3, out=left)
        with torch.cuda.stream(side):
            torch.mul(ready, 5, out=right)
            join.record(side)
        current.wait_event(join)
        torch.add(left, right, out=result)

    graph = FlatGraphRunner(allow_fork_join=True).capture(work)
    assert graph.fork_nodes >= 1 and graph.join_nodes >= 1
    for _ in range(4):
        source.add_(2)
        graph.replay()
        torch.testing.assert_close(result, (source + 1) * 8)
    main.synchronize()


@pytest.mark.skipif(os.environ.get("EMBOQUANT_MODEL") != "cogact", reason="requires CogACT NGC dependencies")
@torch.inference_mode()
def test_cogact_dual_stream_prefix_replay_matches_serial():
    adapter = create_adapter("cogact", adapter_config("cogact"))
    queries = observations("cogact")
    adapter.stage_inputs(queries[0])
    adapter.force_all_routes(4)
    adapter.dual_vision = False
    expected = []
    for query in queries:
        adapter.stage_inputs(query)
        adapter._prefix()
        expected.append(adapter.cognition.cpu())
    adapter.dual_vision = True
    adapter._prefix()
    torch.cuda.synchronize()
    graph = FlatGraphRunner(device=adapter.device, allow_fork_join=True).capture(adapter._prefix)
    assert graph.fork_nodes >= 1 and graph.join_nodes >= 1
    assert adapter.dino_workspace.data_ptr() != adapter.siglip_workspace.data_ptr()
    assert audit_slice_banks(adapter)["derived_banks"] == 0
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    for query, serial in zip(queries, expected, strict=True):
        adapter.stage_inputs(query)
        graph.replay()
        torch.testing.assert_close(adapter.cognition.cpu(), serial, atol=0, rtol=0)
    assert torch.cuda.max_memory_allocated() == before


@pytest.mark.skipif(os.environ.get("EMBOQUANT_MODEL") != "pi05", reason="requires π0.5 NGC dependencies")
@torch.inference_mode()
def test_pi05_final_prefix_cache_and_actions(capsys):
    from statistics import median

    adapter = create_adapter("pi05", adapter_config("pi05"))
    queries = observations("pi05")
    reference = []
    timings = []
    for optimized in (False, True):
        adapter.final_prefix_kv_only = optimized
        adapter.tuning["reuse_producer_scratch"] = optimized
        adapter.calibrate(queries)
        adapter.force_all_routes(4)
        adapter.capture(queries[0])
        times = []
        calls = sum(r["calls"] for r in adapter.graph_dispatch["prefix"])
        assert calls == (178 if optimized else 181)
        for i, query in enumerate(queries):
            result = adapter.run_query(query, "D1")
            times.append(result.elapsed_ms)
            length = 512 + len(adapter.token_ids)
            keys = adapter.keys[:, :length].cpu()
            values = adapter.values[:, :length].cpu()
            if optimized:
                expected_keys, expected_values, expected_actions = reference[i]
                torch.testing.assert_close(keys, expected_keys, atol=0, rtol=0)
                torch.testing.assert_close(values, expected_values, atol=0, rtol=0)
                np.testing.assert_array_equal(result.actions, expected_actions)
            else:
                reference.append((keys, values, result.actions.copy()))
        timings.append(median(times))
        assert audit_slice_banks(adapter)["derived_banks"] == 0
        adapter.release_graphs()
    with capsys.disabled():
        print(f"π0.5 W4 D1 P50 across eight observations, full prefix {timings[0]:.2f} ms, "
              f"final prefix K/V and reused producer scratch {timings[1]:.2f} ms")
