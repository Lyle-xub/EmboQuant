"""Selected GR00T N1.7 full-query graph and mixed native/direct action dispatch."""
import gc
import json
from pathlib import Path
import sys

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
def load(assets, work, observations, checkpoint=None):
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
    pipeline, _ = load(assets, Path(spec["run"]), queries[:1], checkpoint=spec["checkpoint"])
    pipeline(queries[0])
    pipeline.stages.verify_scope()
    return pipeline


@torch.inference_mode()
def replay(assets,work,index):
    _,queries=load_queries(assets.path("request_manifest"),"groot")
    if not 0<=index<len(queries): raise ValueError("Query index out of range")
    q=queries[index]
    pipeline,action=load(assets,work,[q])
    try:
        pipeline(q)
        pipeline.stages.verify_scope()
        forced={}
        for width in (2,4,6,8):
            pipeline.stages.data.force(width)
            value=np.asarray(pipeline(q))
            actual=pipeline.stages.data.audit()
            if (actual["picked"]!=[width]*48 or actual["executed"]!=[width]*48 or
                    value.shape!=(16,7) or not np.isfinite(value).all()):
                raise ValueError(f"Invalid W{width} graph execution")
            forced[width]=len(actual["executed"])
        pipeline.stages.data.force()
        result=np.asarray(pipeline(q))
        actual=pipeline.stages.data.audit()
        if len(actual["executed"])!=48 or result.shape!=(16,7) or not np.isfinite(result).all():
            raise ValueError("Invalid live GR00T graph output")
        kv=pipeline.runtime.cross_cache.proof(actual["picked"][-4:])
        summary=dict(status="PASS",gpu=torch.cuda.get_device_name(),query=q.id,shape=list(result.shape),
                     live_selected_widths=actual["picked"],live_executed_widths=actual["executed"],
                     forced_projection_groups=forced,dit_steps=4,
                     installed_w8_logical_projections=len(action.operands),cross_kv_hits=kv["hits"])
        torch.cuda.synchronize()
        (work/"receipt.json").write_text(json.dumps(summary,indent=2)+"\n")
        print(json.dumps(summary,ensure_ascii=False),flush=True)
    finally:
        pipeline.stages.close()


if __name__=="__main__":
    replay(Assets.load(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
