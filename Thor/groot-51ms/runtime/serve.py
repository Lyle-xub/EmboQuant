"""Selected GR00T N1.7 full-query graph and mixed native/direct action dispatch."""
import gc
import csv
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from action import MixedFactory
from frontend import host_tensor, prepare_aux, install_fa2
from model_session import session_class
from groot_fused_io import ProjectionIO
from groot_prefix_fp8 import PrefixFP8
from groot_prefix_fused import FusedPrefixTail
from groot_prefix_tails import BackboneTails
from native_api import operators
from native_inputs import load_queries
from native_models import groot_observation, load_groot
from pixels import LivePixels
from policy import Pipeline, cache_type, make_factory
from workspace import Assets


@torch.inference_mode()
def load(assets, work, observations, checkpoint=None, arm="D2"):
    if torch.cuda.get_device_capability() != (11, 0):
        raise RuntimeError("This GR00T route requires NVIDIA Thor SM110a")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    import flash_rt
    install_fa2(flash_rt)
    checkpoint = assets.path("checkpoint") if checkpoint is None else Path(checkpoint)
    native = load_groot(checkpoint, assets.path("processor"), observations)
    policy = native.owner
    first = groot_observation(observations[0], policy.language_key)
    aux = prepare_aux(policy, first)
    build = work / "build"
    inputs = LivePixels(policy, host_tensor, observations, build)
    policy.model = None
    del native
    gc.collect()
    torch.cuda.empty_cache()

    dispatch = json.loads((Path(__file__).resolve().parents[1] / "dispatch.json").read_text())
    inventory = []
    prefix = PrefixFP8(build, coarse_w2_slots=dispatch["coarse_w2_slots"])
    def record(bank):
        inventory.append(bank.name)
    factory = prefix.make_factory(make_factory(inventory), on_weight=record)
    action_factory = MixedFactory(factory, inventory)
    plan = json.loads(assets.path("depth_plan").read_text())
    runtime = cache_type(session_class(), build)(checkpoint, aux, plan, action_factory)
    runtime.prepare_dynamic()
    if len(inventory)!=523 or runtime.denoise_width!=[8,4,4,8]:
        raise ValueError("Unexpected GR00T checkpoint bank count or action plan")
    if arm == "D1":
        from thor_residual import FP16Residual, QueryGate, RESIDUAL_ENV

        dynamic = sorted(name for name, widths in plan.items() if len(widths) > 1)
        signatures = tuple(tuple(plan[name][step] for name in dynamic) for step in range(4))
        if not dynamic or runtime.dit.dtype != torch.float16 or not runtime.dit.is_contiguous():
            raise ValueError("Unsupported GR00T residual layout or conditioning plan")
        runtime.residual = FP16Residual(
            Path(os.environ[RESIDUAL_ENV]), steps=4, cross_steps=2, elements=runtime.dit.numel(),
            gate=QueryGate(("wrist", "front"), (18, 24)), signatures=signatures,
        )
    projector = ProjectionIO(build, runtime)
    donor = operators(build).qg128_groot_epilogue
    fallback = projector.egress
    def egress(x,bias,y,residual,rows,cols,tail,stream):
        if bias and tail==0:
            return donor(x,bias,y,rows,cols,False,stream)
        return fallback(x,bias,y,residual,rows,cols,tail,stream)
    projector.egress = egress
    projector.install()
    prefix.install(runtime,projector)
    action = action_factory.install(runtime,runtime.cross_cache)
    tails = BackboneTails(runtime)
    for stage,kernel,rows,cols in dispatch["vector"]:
        tails.vector_proof[stage,kernel,(rows,cols)]={"selected":True}
    if dispatch["attention"] and tails.fa4 is None:
        raise RuntimeError("Missing the selected Thor FA4 backend")
    for site,rows,kv in dispatch["attention"]:
        tails.attention_proof[site,rows,kv]={"selected":True}
    prefix.fused_tail=FusedPrefixTail(build)
    prefix.fused_tail.shapes={tuple(shape):{"selected":True} for shape in dispatch["fused_bias"]}
    return Pipeline(work,runtime,inputs,policy,aux,assets.path("router_calibration")),action


@torch.inference_mode()
def load_session(spec):
    if spec["embodiment_tag"] not in (None, "libero_sim"):
        raise ValueError("The Thor GR00T release profile supports embodiment_tag='libero_sim'")
    assets = Assets.load(spec["assets"])
    _, queries = load_queries(assets.path("request_manifest"), "groot")
    pipeline, _ = load(assets, Path(spec["run"]), queries[:1], checkpoint=spec["checkpoint"],
                       arm=spec.get("arm", "D2"))
    pipeline(queries[0])
    pipeline.stages.verify_scope()
    return pipeline


@torch.inference_mode()
def replay(assets,work,index,arm="D2"):
    _,queries=load_queries(assets.path("request_manifest"),"groot")
    if not 0<=index<len(queries): raise ValueError("Query index out of range")
    q=queries[index]
    pipeline,action=load(assets,work,[q],arm=arm)
    try:
        pipeline(q)
        pipeline.stages.verify_scope()
        forced={}
        pipeline.reuse_enabled = False
        for width in (2,4,6,8):
            pipeline.stages.data.force(width)
            value=np.asarray(pipeline(q))
            actual=pipeline.stages.data.audit()
            if (actual["picked"]!=[width]*48 or actual["executed"]!=[width]*48 or
                    value.shape!=(16,7) or not np.isfinite(value).all()):
                raise ValueError(f"Invalid W{width} graph execution")
            if pipeline.runtime.residual is not None and any(pipeline.runtime.residual.receipt(actual["picked"])["kinds"]):
                raise ValueError("Forced GR00T width probe reused a residual")
            forced[width]=len(actual["executed"])
        pipeline.stages.data.force()
        pipeline.reuse_enabled = True
        result=np.asarray(pipeline(q))
        actual=pipeline.stages.data.audit()
        if len(actual["executed"])!=48 or result.shape!=(16,7) or not np.isfinite(result).all():
            raise ValueError("Invalid live GR00T graph output")
        kv=pipeline.runtime.cross_cache.proof(actual["picked"][-4:])
        summary=dict(status="PASS",gpu=torch.cuda.get_device_name(),query=q.id,shape=list(result.shape),
                     live_selected_widths=actual["picked"],live_executed_widths=actual["executed"],
                     forced_projection_groups=forced,dit_steps=4,
                     installed_w8_logical_projections=len(action.operands),cross_kv_hits=kv["hits"])
        if pipeline.runtime.residual is not None:
            summary.update(arm=arm,residual=pipeline.runtime.residual.receipt(actual["picked"]))
        torch.cuda.synchronize()
        (work/"receipt.json").write_text(json.dumps(summary,indent=2)+"\n")
        print(json.dumps(summary,ensure_ascii=False),flush=True)
    finally:
        pipeline.stages.close()


@torch.inference_mode()
def benchmark(assets, work, arm):
    manifest, queries = load_queries(assets.path("request_manifest"), "groot")
    pipeline, _ = load(assets, work, queries, arm=arm)
    residual = pipeline.runtime.residual
    actions, samples = [], []
    residual_hits = 0
    try:
        pipeline.stages.data.force()
        for _ in range(3):
            for q in queries:
                pipeline(q)
        pipeline.stages.verify_scope()
        with (work / "routes.jsonl").open("x", encoding="utf-8") as routes:
            for rep in range(manifest["repetitions"]):
                for index, q in enumerate(queries):
                    torch.cuda.synchronize()
                    begin = time.perf_counter_ns()
                    value = np.asarray(pipeline(q)).copy()
                    torch.cuda.synchronize()
                    elapsed = (time.perf_counter_ns() - begin) / 1e6
                    actual = pipeline.stages.data.audit()
                    if value.shape != (16, 7) or not np.isfinite(value).all():
                        raise ValueError(f"Invalid GR00T action for {q.id}")
                    row = dict(rep=rep, index=index, query=q.id, seed=q.seed, wall_ms=elapsed)
                    detail = {**row, **actual}
                    if residual is not None:
                        detail["residual"] = residual.receipt(actual["picked"])
                        residual_hits += sum(kind != 0 for kind in detail["residual"]["kinds"])
                    routes.write(json.dumps(detail) + "\n")
                    actions.append(value)
                    samples.append(row)
        np.save(work / "actions.npy", np.stack(actions), allow_pickle=False)
        with (work / "samples.csv").open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=samples[0])
            writer.writeheader()
            writer.writerows(samples)
        latency = [row["wall_ms"] for row in samples]
        status = dict(status="PASS", arm=arm, samples=len(samples), router_slots=48, denoise_steps=4,
                      gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda,
                      latency_ms={f"p{p}": float(np.percentile(latency, p)) for p in (10, 50, 90)})
        if residual is not None:
            status["residual_hits"] = residual_hits
        (work / "status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(status), flush=True)
    finally:
        pipeline.close()


if __name__=="__main__":
    assets = Assets.load(sys.argv[1])
    work = Path(sys.argv[2])
    arm = sys.argv[4] if len(sys.argv) > 4 else "D2"
    if sys.argv[3] == "benchmark":
        benchmark(assets, work, arm)
    else:
        replay(assets, work, int(sys.argv[3]), arm)
