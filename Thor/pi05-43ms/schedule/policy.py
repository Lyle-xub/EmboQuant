"""Bound prefix caches, the live 55-slot router and the full PI0.5 query."""
import argparse
import csv
from contextlib import ExitStack
import gc
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from action_io import install_action_io
from weights import PackedLoader, read
from compact_gate import CompactGateMixin
from live_router import LiveRouter, SLOT_COUNT, WIDTHS
from live_vision_bank import VisionPrimaryBank
from native_inputs import load_queries
from prefix_cache import PrefixPayloads
from prefix_live_nvfp4 import qualify_prefix
from prefix_overlap import reshape_fixed_geometry
from prefix_rope import PrefixRope
from router_weights import load_router_weights
from single_bank import SingleBankDense
from stage_times import StageEvents
from query import infer_with_noise, invoke_with_noise
from visual_up import VisualCompactUp
from weight_arena import LoadArena

CONFIG = Path(__file__).resolve().parents[1] / "config"

class LivePrimary(CompactGateMixin, SingleBankDense):
    """An E4M3 W8 primary that restores W2, W4 and W6 exactly on every MLP."""
    def bind_minor(self):
        records = read(CONFIG/"selection.json")["minor"]
        self.qualified_tiles.clear()
        for row in records:
            name = row["selected"]
            if name != "canonical":
                self.qualified_tiles[row["k"],row["n"],row["width"]] = int(name.removeprefix("tiled"))
        return records

    def __init__(self,run,palette=False):
        from bank_fast import install_fast_bank

        super().__init__(run)
        self.palette = palette
        install_fast_bank(self,run)

    def replace_bank(self,w,widths):
        if self.palette and self.large(w):
            w.w2_digits = w.words[0].clone()
        return super().replace_bank(w,widths)

    def retain_w2_digits(self,qualified):
        """Keep the compact W2 source only where the measured NVFP4 path passed."""
        kept = []
        for w in self.bank_projections:
            if qualified and qualified.uses_nvfp4(w.layer,2):
                kept.append(w)
            else:
                w.w2_digits = None
        if not kept:
            return None
        nbytes = sum(w.w2_digits.nbytes for w in kept)
        storage = LoadArena(nbytes)
        for w in kept:
            w.w2_digits = storage.take(w.w2_digits)
        torch.cuda.synchronize()
        return storage


def arena_budget(dispatch):
    """All layers, four digits per weight, one affine pair per QG128."""
    weights = {(m,n,k) for item in dispatch for m,n,k in (item["shape"],)}
    prefix_rows = {m for m,_,_ in weights if m not in (10,512)}
    if len(weights)!=12 or len(prefix_rows)!=1:
        raise ValueError("Unexpected Thor projection budget geometry")
    size = 1024**2
    for m,n,k in weights:
        layers = {10:18,512:27}.get(m,18 if n==2560 else 17)
        size += layers*n*(16*((k+15)//16)+4*((k+127)//128))
    return size


def cpu_route(router):
    picked, executed = (t.cpu().tolist() for t in (router.picked,router.executed))
    if picked != executed or len(picked)!=SLOT_COUNT or not set(picked)<=set(WIDTHS):
        raise ValueError(("Invalid or remapped runtime width",picked,executed))
    return picked,executed



@torch.inference_mode()
def prepare_model(native, checkpoint, queries, *, timing=True, arm="D2"):
    import flash_rt
    from flash_rt.frontends.torch.pi05_thor import Pi05TorchFrontendThor

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    if torch.cuda.get_device_capability()!=(11,0):
        raise ValueError("Expected NVIDIA Thor SM110")
    if len({q.instruction for q in queries})!=1:
        raise ValueError("This captured prefix requires the same instruction throughout a run")
    dispatch=read(CONFIG/"dispatch.json")
    dense=LivePrimary(native,palette=True)
    vision_bank=VisionPrimaryBank(dense)
    dense.visual_tail=VisualCompactUp(native)
    install_action_io(dense,native,"output")
    rope=PrefixRope()
    loader=PackedLoader(dense)
    loader.arena=LoadArena(arena_budget(dispatch))
    with loader.use:
        model=flash_rt.load_model(str(checkpoint),config="pi05",hardware="thor",framework="torch",
                                  num_views=2,use_fp8=True,use_fp16=False,use_fp4=False,use_fa4=True)
    torch.cuda.synchronize()
    loader.qualified()
    for projection in loader.projections.values():
        if projection.special is not None or projection.words is None or tuple(projection.gains)!=WIDTHS:
            raise ValueError("A QG128 bank is missing a routed width")
    frontend=model.pipeline
    if type(frontend) is not Pi05TorchFrontendThor or not frontend.use_fp8:
        raise ValueError("Expected the native FlashRT Thor FP8 frontend")
    model.set_prompt(queries[0].instruction)
    observations=[dict(image=q.front224,wrist_image=q.wrist224,state=q.state) for q in queries]
    model.calibrate(observations,percentile=99.9,verbose=False)
    torch.cuda.synchronize()
    if not frontend._real_data_calibrated or (tuple(frontend._g_noise.shape),frontend.steps,frontend.num_views)!=((10,32),10,2):
        raise ValueError("PI0.5 requires two views and ten complete action steps")

    cal=read(CONFIG/"router.json")
    net=load_router_weights()
    mlp=np.concatenate([np.asarray(net[k],dtype=np.float32).ravel() for k in ("w1","b1","w2")])
    router=LiveRouter(native,dense,frontend,loader.projections,(mlp,cal["scales"],cal["bias"]))
    if arm == "D1":
        from thor_residual import FP16Residual, QueryGate, RESIDUAL_ENV

        router.residual = FP16Residual(Path(os.environ[RESIDUAL_ENV]), steps=10, cross_steps=6,
                                       elements=10 * 1024, gate=QueryGate(("front224", "wrist224"), (24, 24)))
    dense.compact_sidecar()
    gc.collect()
    torch.cuda.empty_cache()
    shapes={({"vision":512,"prefix":frontend.Se,"action":10}[w.stage],w.n,w.k) for w in loader.projections.values()}
    reshape_fixed_geometry(dense,shapes,dispatch)
    dense.visual_tail.qualify(dense,shapes)
    if not dense.visual_tail.qualify_compact(dense)["qualified"]:
        raise ValueError("Visual Up failed same-operand qualification")
    dense.prepare_extended(loader.projections)
    dense.bind_minor()
    proof=dense.proof()
    if len(proof["banks"])!=115 or any(set(b["bitwise"])!=set(WIDTHS) or not all(b["bitwise"].values()) for b in proof["banks"]):
        raise ValueError("Primary operands failed four-width byte qualification")
    prefix,_=qualify_prefix(native,dense,frontend,loader.projections,palette_w2=True)
    if prefix is None:
        raise ValueError("Missing selected W2 prefix routes")
    dense.w2_arena=dense.retain_w2_digits(prefix)
    gc.collect()
    torch.cuda.empty_cache()

    clock = StageEvents() if timing else None
    with ExitStack() as hooks:
        if clock is not None:
            hooks.enter_context(clock.wrap(frontend, routed=True))
        hooks.enter_context(dense.compact_capture(router))
        hooks.enter_context(prefix.capture(router))
        hooks.enter_context(rope.capture(router))
        hooks.enter_context(dense.visual_tail.capture(router))
        dense.prefix_payloads=PrefixPayloads(router,native)
        router.capture_pipeline()
    if clock is not None and (len(clock.count) != 6 or any(n != 1 for n in clock.count.values())):
        raise ValueError("Unexpected graph stage boundaries")
    # Native graph nodes retain addresses, so their allocation owners must outlive capture.
    router.model_allocations = loader, prefix
    return model, router, clock, prefix


class Pi05Session:
    def __init__(self, model, router, prompt):
        self.model, self.router, self.prompt = model, router, prompt

    def set_prompt(self, prompt):
        if prompt != self.prompt:
            raise ValueError("The Thor PI0.5 session uses the prompt from its calibration profile")

    @torch.inference_mode()
    def infer(self, observation, *, initial_noise=None):
        self.router.force.fill_(-1)
        if self.router.residual is not None:
            self.router.residual.begin()
        return infer_with_noise(self.model, observation, initial_noise)

    predict = infer

    def close(self):
        for graph in self.router.graphs:
            graph.close()


def load_session(spec):
    from workspace import Assets

    assets = Assets.load(spec["assets"])
    _, queries = load_queries(assets.path("request_manifest"), "pi05")
    model, router, _, _ = prepare_model(Path(os.environ["QMQ_PI05_NATIVE"]), Path(spec["checkpoint"]),
                                        queries, timing=False, arm=spec.get("arm", "D2"))
    first = queries[0]
    session = Pi05Session(model, router, first.instruction)
    session.infer(dict(image=first.front224, wrist_image=first.wrist224, state=first.state), initial_noise=first.noise)
    return session


@torch.inference_mode()
def run(native, out, checkpoint, request_manifest, audit=False, arm="D2"):
    manifest, queries = load_queries(request_manifest, "pi05")
    model, router, clock, prefix = prepare_model(native, checkpoint, queries, arm=arm)
    residual = router.residual

    def replay(index,force=None,timed=False):
        router.force.fill_(-1 if force is None else force//2-1)
        router.picked.fill_(-1)
        router.executed.fill_(-1)
        torch.cuda.synchronize()
        if timed:
            clock.start()
        begin=time.perf_counter_ns()
        if residual is not None:
            residual.begin(queries[index], enabled=force is None)
        action=invoke_with_noise(model,queries[index]).copy()
        torch.cuda.synchronize()
        elapsed=(time.perf_counter_ns()-begin)/1e6
        if action.shape!=(10,7) or not np.isfinite(action).all():
            raise ValueError("Invalid complete PI0.5 action")
        picked,_=cpu_route(router)
        if force is not None and picked!=[force]*SLOT_COUNT:
            raise ValueError("Forced probe failed the native execution markers")
        if force is not None and residual is not None and any(residual.receipt(picked)["kinds"]):
            raise ValueError("Forced PI0.5 width probe reused a residual")
        return action,picked,elapsed,clock.values() if timed else {}

    try:
        forced=[replay(0,width)[0] for width in WIDTHS]
        for _ in range(3):
            for i in range(len(queries)): replay(i)
        gc.collect()
        torch.cuda.empty_cache()
        actions,choices,rows=[],[],[]
        reuse=[]
        for rep in range(manifest["repetitions"]):
            for i,q in enumerate(queries):
                a,picks,ms,stages=replay(i,timed=True)
                actions.append(a); choices.append(picks)
                rows.append(dict(rep=rep,index=i,query=q.id,wall_ms=ms,**stages))
                if residual is not None:
                    reuse.append(dict(rep=rep,index=i,query=q.id,**residual.receipt(picks)))
        np.save(out/"actions.npy",np.stack(actions),allow_pickle=False)
        if audit or residual is not None:
            np.save(out/"forced-actions.npy",np.stack(forced),allow_pickle=False)
            (out/"routes.json").write_text(json.dumps(choices)+"\n")
            with (out/"samples.csv").open("w",newline="") as file:
                writer=csv.DictWriter(file,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
        status=dict(status="PASS",n=len(actions),router_slots=SLOT_COUNT,
                    full_vision_views=2,denoising_steps=10,action_shape=[10,7],live_d_routes=True,
                    nvfp4_selected_branches=len(prefix.eligible),
                    latency_ms={f"p{v}":float(np.percentile([r["wall_ms"] for r in rows],v)) for v in (10,50,90,95)},
                    stages_p50_ms={key:float(np.median([r[key] for r in rows])) for key in ("vision_ms","prefix_ms","action_ms")})
        if residual is not None:
            (out/"residual-receipts.json").write_text(json.dumps(reuse, indent=2)+"\n")
            status.update(arm=arm, residual_hits=sum(kind != 0 for row in reuse for kind in row["kinds"]))
        (out/"status.json").write_text(json.dumps(status,indent=2)+"\n")
        print(json.dumps(status),flush=True)
    finally:
        for graph in router.graphs:graph.close()


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--native",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--checkpoint",type=Path,required=True)
    ap.add_argument("--requests",type=Path,required=True)
    ap.add_argument("--audit",action="store_true")
    ap.add_argument("--arm", choices=("D1", "D2"), default="D2")
    a=ap.parse_args()
    run(a.native,a.output,a.checkpoint,a.requests,a.audit,a.arm)
