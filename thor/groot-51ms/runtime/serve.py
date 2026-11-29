"""Selected GR00T N1.7 full-query graph and mixed native/direct action dispatch."""
import ctypes as ct
import gc
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

from action import MixedFactory
from frontend import prepare_overlay
from groot_fused_io import ProjectionIO
from groot_prefix_fp8 import PrefixFP8
from groot_prefix_fused import FusedPrefixTail
from groot_prefix_tails import BackboneTails
from native_inputs import load_queries
from native_models import groot_observation, load_groot
from pixels import LivePixels
from policy import Pipeline, cache_type, make_factory


@torch.inference_mode()
def load(xubo, work, observations):
    if torch.cuda.get_device_capability() != (11, 0):
        raise RuntimeError("This GR00T route requires NVIDIA Thor SM110a")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    history = xubo / "vla-full-query-20261128"
    runs = history / "Results/comparison-thor"
    shared = runs / "20261128-v1"
    donors = runs / "20261128-sbq-v2/source"
    west = donors / "thor-groot-sbq-west-20261128"
    overlay = work / "overlay"
    overlay.mkdir()
    route, _, _ = prepare_overlay(
        west, shared / "source/FlashRT-upstream", history / "a16-gr-cog-optin-20261128", overlay,
        donors / "groot-sbq-sm110a-catalog/catalog.json",
    )
    checkpoint = shared / "checkpoints/groot-libero_10"
    native = load_groot(xubo, checkpoint, observations, "native")
    policy = native.owner
    first = groot_observation(observations[0], policy.language_key)
    aux = route["release_aux"](policy, first)
    build = work / "build"
    route["host_tensor"] = LivePixels(policy, route["host_tensor"], observations, build)
    policy.model = None
    del native
    gc.collect()
    torch.cuda.empty_cache()

    dispatch = json.loads((work / "code/dispatch.json").read_text())
    inventory = []
    prefix = PrefixFP8(build, coarse_w2_slots=dispatch["coarse_w2_slots"])
    def record(bank):
        inventory.append(bank.name)
    factory = prefix.make_factory(make_factory(inventory), on_weight=record)
    action_factory = MixedFactory(factory, inventory)
    plan = json.loads((west / "groot/groot-droid-plan.json").read_text())
    runtime = cache_type(route["session_class"](), build / "libcross_cache.so")(checkpoint, aux, plan, action_factory)
    runtime.prepare_dynamic()
    if len(inventory)!=523 or runtime.denoise_width!=[8,4,4,8]:
        raise ValueError("Unexpected original checkpoint bank count or West action plan")
    projector = ProjectionIO(build / "libgroot_fused_io.so", runtime)
    donor = ct.CDLL(str(build / "libqg128_action_chain.so")).qg128_groot_epilogue
    donor.argtypes = [ct.c_void_p]*3+[ct.c_int,ct.c_int,ct.c_bool,ct.c_void_p]
    donor.restype = ct.c_int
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
    return Pipeline(work,runtime,route,policy,aux),action


@torch.inference_mode()
def replay(xubo,work,index):
    manifest=xubo/"vla-full-query-20261128/Results/comparison-thor/20261128-v1/inputs/manifest.json"
    _,queries=load_queries(manifest,"groot")
    if not 0<=index<len(queries): raise ValueError("Query index out of range")
    q=queries[index]
    pipeline,action=load(xubo,work,[q])
    try:
        initial=pipeline(q)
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
    replay(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
