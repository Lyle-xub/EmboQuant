"""Fair FP32/packed baselines with correctness gating and explicit timing scopes."""
import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone, timedelta
import hashlib
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from gpu_vec_lut import (pack_weights, dense_weights, torch_fp32_gemm, direct_ternary_mm,
    vec_lut_mm, build_global_lut, lookup_global_lut, fused_transposed, optimized_raw, FusedConfig)
from gpu_vec_lut.config import config_for_impl
from gpu_vec_lut.v2 import v2_config, direct_config
from gpu_vec_lut.v3 import large_config, kernel_spec, auto_impl, previous_auto_impl
from gpu_vec_lut.v4 import n128_config
from gpu_vec_lut._ext import backend_name
from gpu_vec_lut._nvrtc import resources
from gpu_vec_lut.environment import environment
from benchmarks.timing import measure_many, peak_memory, summarize

ROOT = Path(__file__).resolve().parents[1]
IMPLEMENTATIONS = ["torch_fp32_gemm", "direct_naive", "direct_tiled", "global_lut",
                   "fused_v1", "fused_tiled", "fused_s2", "fused_topo", "fused_staged", "fused_fp16lut"]
IMPLEMENTATIONS += ["direct_split","direct_tuned","fused_fast","fused_v2_full","fused_factorized",
                    "fused_batched","fused_coalesced","fused_split"]
IMPLEMENTATIONS += ["fused_auto","fused_large","fused_reuse","fused_vector","fused_word"]
IMPLEMENTATIONS += ["fused_n128","fused_auto_v3"]
V2_IMPLS = {"fused_fast","fused_v2_full","fused_factorized","fused_batched","fused_coalesced","fused_split"}
V3_IMPLS = {"fused_large","fused_reuse","fused_vector","fused_word"}
V4_IMPLS = {"fused_n128"}
CSV_FIELDS = ["timestamp", "gpu", "sm", "commit", "backend", "impl", "N", "M", "K", "g",
              "activation_dtype", "lut_dtype", "n_tile", "m_tile", "k_groups_per_tile",
              "scope", "timing_mode", "status", "correct", "median_us", "p10_us", "p90_us",
              "workspace_bytes", "shared_bytes", "peak_memory_bytes", "incremental_peak_bytes",
              "packed_bytes", "effective_bpw", "max_abs", "max_rel", "rmse",
              "speedup_vs_direct", "speedup_vs_direct_naive", "speedup_vs_torch",
              "T_pack", "T_Xtranspose", "T_build", "T_lookup", "T_fused", "T_Ytranspose", "T_e2e",
              "registers", "local_bytes", "active_blocks_per_sm", "reason"]


def metadata():
    commit = (subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
              if shutil.which("git") else None)
    sources = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
               for directory in ("gpu_vec_lut", "benchmarks")
               for p in (ROOT / directory).rglob("*") if p.suffix in (".py", ".cu", ".cuh", ".cpp")}
    return dict(timestamp=datetime.now(timezone(timedelta(hours=8))).isoformat(),
                timezone="Asia/Shanghai", environment=environment(),
                commit=commit.stdout.strip() if commit is not None and commit.returncode == 0 else "nogit",
                source_sha256=sources, tf32=False, clock_policy="unchanged; not locked",
                notes=["launch_included includes possible host launch gaps in GPU stream time",
                       "graph_replay uses identical batch size for every candidate within a shape",
                       "T_pack is one-time synchronized wall time; five samples; not in inference",
                       "P1-P3 backend selected by environment; P4/V2 specializations use NVRTC",
                       "V2 kernel_only includes partial kernel AND reduction; row-major input/output require no transforms",
                       "phase medians are independent, not additive",
                       "no Nsight counters: bank conflicts/achieved occupancy/DRAM bandwidth N/A"])


def errors(actual, expected):
    d = (actual - expected).double()
    return dict(max_abs=d.abs().max().item(),
                max_rel=(d.abs() / expected.double().abs().clamp_min(1e-6)).max().item(),
                rmse=d.square().mean().sqrt().item())


@torch.no_grad()
def packing_time(w, g):
    samples = []
    for _ in range(5):
        torch.cuda.synchronize()
        start = time.perf_counter()
        p = pack_weights(w, g)
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - start) * 1e6)
    return p, summarize(samples)


def _kernel_resources(impl, cfg, g, device):
    if impl == "torch_fp32_gemm":
        return {}
    if impl == "direct_tiled":
        return resources("direct_tiled.cu", impl, device, (("GROUP", g),))
    if cfg is not None:
        return resources("optimized_vec_lut.cu", "fused_optimized", device,
                         cfg.definitions(g), cfg.shared_bytes(g))
    if backend_name() != "nvrtc":
        return {"resource_note": "AOT attributes NOT COLLECTED"}
    if impl == "direct_naive":
        return resources("direct_ternary.cu", impl, device)
    if impl == "fused_v1":
        return resources("fused_vec_lut.cu", impl, device, shared=3**g * 32 * 4)
    return {}


@torch.no_grad()
def benchmark_case(N, M, K, g, *, implementations=None, warmup=20, repetitions=100,
                   graph_batch=1, seed=20261021, meta=None):
    if min(N, M, K) <= 0:
        raise ValueError("N, M, K must be positive")
    meta = meta or metadata()
    implementations = implementations or IMPLEMENTATIONS
    if not torch.cuda.is_available():
        return dict(rows=[dict(status="NOT RUN", reason="no usable CUDA GPU", N=N, M=M, K=K, g=g)],
                    preprocessing={}, stages={})
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(seed)
    x = torch.randn(N, K, device="cuda", dtype=torch.float32)
    w = torch.randint(-1, 2, (M, K), device="cuda", dtype=torch.int8)
    p, pack = packing_time(w, g)
    wt = dense_weights(p)
    expected = torch_fp32_gemm(x, wt)
    xt = x.T.contiguous()
    saved_yt = expected.T.contiguous()
    G, Q = p.data.shape[0], 3**g
    cap = 256 * 1024**2
    prop = torch.cuda.get_device_properties(x.device)
    shared_fields = dict(timestamp=meta["timestamp"], gpu=prop.name, sm=f"{prop.major}{prop.minor}",
                         commit=meta["commit"], N=N, M=M, K=K, g=g, seed=seed,
                         activation_dtype="float32", packed_bytes=p.data.numel(),
                         effective_bpw=8 * p.data.numel() / (M * K), T_pack=pack["median_us"])
    rows, functions, details = [], {}, {}
    stages = {
        "T_Xtranspose": lambda: x.T.contiguous(),
        "T_Ytranspose": lambda: saved_yt.T.contiguous(),
    }
    cached_lut = None
    if G * Q * N * 4 <= cap:
        cached_lut = build_global_lut(x, g)
        stages["T_build"] = lambda: build_global_lut(x, g)
        stages["T_lookup"] = lambda: lookup_global_lut(cached_lut, p)
    for name in implementations:
        impl = "fused_auto" if name == "fused" else name
        resolved = (auto_impl(N,M,K,g) if impl=="fused_auto" else
                    previous_auto_impl(N,M,K,g) if impl=="fused_auto_v3" else impl)
        cfg, vcfg, transposed, workspace = None, None, False, 0
        extra = {}
        if impl == "global_lut" and G * Q * N * 4 > cap:
            rows.append(dict(shared_fields, impl=impl, status="SKIPPED", correct=None,
                             reason=f"global LUT exceeds {cap} byte cap"))
            continue
        try:
            if impl == "torch_fp32_gemm":
                raw = e2e = lambda: torch_fp32_gemm(x, wt)
            elif impl in ("direct_naive", "direct_tiled", "direct_split", "direct_tuned"):
                raw = e2e = lambda impl=impl: direct_ternary_mm(x, p, impl=impl)
                if impl in ("direct_split","direct_tuned"):
                    dc=direct_config(N,K) if impl=="direct_tuned" else dict(n_tile=4,split_k=16)
                    splits=min(dc["split_k"],G)
                    workspace=splits*N*M*4 if splits>1 else 0
                    extra.update(split_k=splits,direct_n_tile=dc["n_tile"])
            elif impl == "global_lut":
                workspace = G * Q * N * 4
                raw = e2e = lambda: vec_lut_mm(x, p, impl="global_lut")
            elif impl == "fused_v1":
                raw = lambda: fused_transposed(xt, p)
                e2e = lambda: vec_lut_mm(x, p, impl="fused_v1")
                transposed = True
            elif resolved in V2_IMPLS | V3_IMPLS | V4_IMPLS:
                vcfg=(n128_config(g,x.device) if resolved in V4_IMPLS else large_config(resolved,N,M,K,g) if resolved in V3_IMPLS
                      else v2_config(resolved,N,M,K,g)).validate(g,x.device)
                raw = e2e = lambda impl=impl:vec_lut_mm(x,p,impl=impl)
                splits=min(vcfg.split_k,G)
                workspace=splits*N*M*4 if splits>1 else 0
                if resolved in V4_IMPLS and vcfg.prebuilt:
                    import math
                    workspace+=math.prod(vcfg.table_shape(N,K,g))*4
                extra.update(asdict(vcfg))
                extra["split_k"]=splits
                extra["resolved_impl"]=resolved
            else:
                cfg = config_for_impl(impl).validate(g, x.device)
                raw = lambda cfg=cfg: optimized_raw(x if cfg.row_major else xt, p, cfg)
                e2e = lambda cfg=cfg, impl=impl: vec_lut_mm(x, p, impl=impl, config=cfg)
                transposed = not cfg.row_major
            y = e2e()
            err = errors(y, expected)
            atol = .06 if cfg is not None and cfg.lut_dtype == "float16" else 1e-3
            torch.testing.assert_close(y, expected, rtol=1e-3, atol=atol)
            yr = raw()
            torch.testing.assert_close(yr.T if transposed else yr, y, rtol=0, atol=0)
            if vcfg and resolved in V4_IMPLS:
                attribute=resources("vec_lut_v4.cu","vec_lut_v4",x.device,vcfg.definitions(g),vcfg.shared_bytes(g))
            elif vcfg and resolved in V3_IMPLS:
                filename,kernel,defs=kernel_spec(resolved,vcfg,g)
                attribute=resources(filename,kernel,x.device,defs,vcfg.shared_bytes(g))
            elif vcfg:
                attribute=resources("vec_lut_v2.cu","vec_lut_v2",x.device,vcfg.definitions(g),vcfg.shared_bytes(g))
            elif impl in ("direct_split","direct_tuned"):
                attribute=resources("direct_split.cu","direct_split",x.device,(("GROUP",g),("DN",extra["direct_n_tile"])))
            else:
                attribute = _kernel_resources(impl, cfg, g, x.device)
            attribute.pop("backend", None)
            common = dict(shared_fields, impl=impl, status="PASS", correct=True, **err,
                          atol=atol, rtol=1e-3, warmup=warmup, repetitions=repetitions,
                          graph_batch=graph_batch, backend="torch" if impl == "torch_fp32_gemm"
                          else "nvrtc" if cfg or vcfg or impl in ("direct_tiled","direct_split","direct_tuned") else backend_name(),
                          lut_dtype=cfg.lut_dtype if cfg else "float32" if "fused" in impl or impl == "global_lut" else None,
                          n_tile=cfg.n_tile if cfg else vcfg.n_tile if vcfg else 32 if impl == "fused_v1" else None,
                          m_tile=cfg.m_tile if cfg else vcfg.m_tile if vcfg else 16 if impl == "fused_v1" else None,
                          k_groups_per_tile=cfg.k_groups_per_tile if cfg else vcfg.groups_per_tile if vcfg else 1 if impl == "fused_v1" else None,
                          shared_bytes=cfg.shared_bytes(g) if cfg else vcfg.shared_bytes(g) if vcfg else Q * 32 * 4 if impl == "fused_v1" else 0,
                          **attribute)
            common.update(extra)
            for scope, fn in (("kernel_only", raw), ("e2e", e2e)):
                key = f"{impl}/{scope}"
                functions[key] = fn
                conversion_bytes = ((N*K*4 if not x.T.is_contiguous() else 0) +
                                    (N*M*4 if not saved_yt.T.is_contiguous() else 0)) if transposed and scope == "e2e" else 0
                details[key] = dict(common, scope=scope, workspace_bytes=workspace + conversion_bytes,
                                    **peak_memory(fn))
            del y, yr
        except (ValueError, RuntimeError, AssertionError) as exc:
            # Retain failure; never convert a failed correctness check into performance evidence.
            rows.append(dict(shared_fields, impl=impl, status="FAILED", correct=False, reason=str(exc)))
            print(f"FAILED N={N} M={M} K={K} g={g} {impl}: {exc}", flush=True)
    measured_stages = {}
    for mode in ("launch_included", "graph_replay"):
        # Both scopes and all baselines are interleaved, in randomized order.
        timing = measure_many(functions, warmup=warmup, repetitions=repetitions, mode=mode,
                              graph_batch=graph_batch, seed=seed) if functions else {}
        stage_timing = measure_many(stages, warmup=warmup, repetitions=repetitions, mode=mode,
                                   graph_batch=graph_batch, seed=seed)
        measured_stages[mode] = stage_timing
        for key, values in timing.items():
            impl, scope = key.split("/")
            ref_direct = timing.get(f"direct_tiled/{scope}")
            ref_naive = timing.get(f"direct_naive/{scope}")
            ref_torch = timing.get(f"torch_fp32_gemm/{scope}")
            row = dict(details[key], timing_mode=mode, **values,
                       speedup_vs_direct=ref_direct["median_us"]/values["median_us"] if ref_direct else None,
                       speedup_vs_direct_naive=ref_naive["median_us"]/values["median_us"] if ref_naive else None,
                       speedup_vs_torch=ref_torch["median_us"]/values["median_us"] if ref_torch else None,
                       T_e2e=timing[f"{impl}/e2e"]["median_us"])
            candidates=[v["median_us"] for k,v in timing.items()
                        if k.startswith("direct_") and k.endswith("/"+scope)]
            row["speedup_vs_best_direct"]=min(candidates)/values["median_us"] if candidates else None
            row.update({name: record["median_us"] for name, record in stage_timing.items()})
            row["T_fused"] = timing[f"{impl}/kernel_only"]["median_us"] if impl.startswith("fused") else None
            rows.append(row)
    torch.cuda.synchronize()
    return dict(rows=rows, preprocessing={"packing": pack, "dense_weight_bytes": wt.numel()*4},
                stages=measured_stages)


def save_result(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    # Keep every non-sample scalar, including unsupported and failed records.
    fields = list(CSV_FIELDS)
    for row in payload["rows"]:
        for key, value in row.items():
            if key not in fields and key != "samples_us" and not isinstance(value, (dict, list)):
                fields.append(key)
    with path.with_suffix(".csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(payload["rows"])


def main():
    parser = argparse.ArgumentParser()
    for name, default in (("N", 32), ("M", 4096), ("K", 4096)):
        parser.add_argument("--" + name, type=int, default=default)
    parser.add_argument("--group-size", type=int, choices=[3,4,5], default=5)
    parser.add_argument("--impl", default="all", choices=["all", "fused"] + IMPLEMENTATIONS)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repetitions", type=int, default=100)
    parser.add_argument("--graph-batch", type=int, default=1)
    parser.add_argument("--output", default="results/single.json")
    args = parser.parse_args()
    meta = metadata()
    selected = IMPLEMENTATIONS if args.impl == "all" else list(dict.fromkeys(
        ["torch_fp32_gemm", "direct_naive", "direct_tiled", args.impl]))
    result = benchmark_case(args.N, args.M, args.K, args.group_size, implementations=selected,
                            warmup=args.warmup, repetitions=args.repetitions, graph_batch=args.graph_batch, meta=meta)
    payload = dict(meta, rows=result["rows"], cases=[result])
    save_result(payload, args.output)
    for row in result["rows"]:
        if row.get("timing_mode") == "graph_replay" and row["scope"] == "e2e":
            print(row["impl"], f'{row["median_us"]:.3f} us', f'direct speedup={row["speedup_vs_direct"]:.4f}')
    if any(r["status"] == "FAILED" for r in result["rows"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
