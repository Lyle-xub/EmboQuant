"""Exercise all four CUDA graph arms, then benchmark the live activation router."""
import csv
from statistics import median
from collections import Counter
from contextlib import ExitStack
import gc
import gzip
import json
import time

import numpy as np
import torch

from action_io import install_action_io
from bench_vision_prefix import PackedLoader, memory_tracker, read, save
from compact_gate import CompactGateMixin
from live_router import LiveRouter, SLOT_COUNT, VLM_SLOTS, WIDTHS, kernel_class, slot_identity, trace_route_intervals
from native_inputs import load_queries
from prefix_overlap import reshape_fixed_geometry
from prefix_rope import PrefixRope
from single_bank import SingleBankDense
from stage_times import StageEvents
from upstream_bench import invoke_with_noise
from visual_up import VisualCompactUp
from weight_arena import LoadArena




class LivePrimary(CompactGateMixin, SingleBankDense):
    """An E4M3 W8 primary that restores W2, W4 and W6 exactly on every MLP."""
    def bind_minor(self, run):
        records = read(run/"config/selection.json")["minor"]
        self.qualified_tiles.clear()
        for row in records:
            name = row["selected"]
            if name != "canonical":
                self.qualified_tiles[row["k"],row["n"],row["width"]] = int(name.removeprefix("tiled"))
        return records

    def __init__(self,run,palette=False):
        from bank_fast import install_fast_bank

        # Disable the inherited fixture selection. The full MLP geometry owns this layout.
        super().__init__(run,np.empty((0,SLOT_COUNT),dtype=np.int32),1)
        self.eligible = set(range(17))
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


def collect_profile(out, name, replay, cases, known, use_nvfp4):
    from torch.profiler import profile, ProfilerActivity

    passes = []
    outputs = []
    with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA]) as prof:
        for query,force in cases:
            row,action = replay(query,force)
            passes.append(row)
            outputs.append(action)
    tracefile = out/f"{name}-trace.json.gz"
    prof.export_chrome_trace(str(tracefile))
    with gzip.open(tracefile,"rt",encoding="utf-8") as f:
        events = json.load(f)["traceEvents"]
    intervals = trace_route_intervals(events,passes,known,use_nvfp4)
    kernels = Counter(e["name"] for e in events if e.get("cat")=="kernel")
    launches = sum(e.get("name")=="cudaGraphLaunch" for e in events)
    return passes,outputs,intervals,kernels,launches


@torch.inference_mode()
def run_live(run,out,mode):
    import flash_rt
    from flash_rt.frontends.torch.pi05_thor import Pi05TorchFrontendThor
    from flash_rt.hardware.thor import fa4_backend
    from run_flashrt_c import pi05_observation, validate_action

    start = time.perf_counter()
    if mode != "primary+vision-primary+minor-tune+palette-w2":
        raise ValueError("Only the selected PI0.5 policy is packaged")
    schedule,*options = mode.split("+")
    if schedule not in ("band4limit","retile","primary"):
        raise ValueError(f"Unhandled live schedule {schedule}")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    if torch.cuda.get_device_capability()!=(11,0):
        raise ValueError("Expected Thor SM110")
    manifest, queries = load_queries(run/"inputs/manifest.json","pi05")
    frozen = read(run/"frozen-d/actual-config.json")
    old_widths = np.array(frozen["forced_routes"],dtype=np.int32)
    if old_widths.shape!=(8,SLOT_COUNT) or len(queries)!=8 or manifest["archive_sha256"]!=frozen["fixture_sha256"]:
        raise ValueError("The frozen fixture for comparison changed")
    known = [set(map(int,column)) for column in old_widths.T]
    dispatch = read(run/"config/dispatch.json")
    timing = {}
    state,snapshot = memory_tracker()
    with state:
        palette = "palette-w2" in options
        dense = LivePrimary(run,palette=palette)
        vision_bank = None
        if "vision-primary" in options:
            if schedule!="primary":
                raise ValueError("Vision primary layout requires exact lane-residual recovery")
            from live_vision_bank import VisionPrimaryBank
            vision_bank = VisionPrimaryBank(dense)
        dense.visual_tail = VisualCompactUp(run)
        install_action_io(dense,run,"output")
        rope = PrefixRope()
        loader = PackedLoader(dense,"full",None)
        loader.arena = LoadArena(arena_budget(dispatch))
        load_time = time.perf_counter()
        checkpoint = run/"checkpoints/pi05_libero_pytorch"
        with loader.use:
            model = flash_rt.load_model(str(checkpoint),config="pi05",hardware="thor",framework="torch",
                                        num_views=2,use_fp8=True,use_fp16=False,use_fp4=False,use_fa4=True)
        torch.cuda.synchronize()
        timing["load_and_repack_s"] = time.perf_counter()-load_time
        loader.qualified()
        save(out/"arena.json",loader.arena.metadata())
        for projection in loader.projections.values():
            if projection.special is not None or projection.words is None or tuple(projection.gains)!=WIDTHS:
                raise ValueError("All four widths must share one complete QG128 bank")
        f = model.pipeline
        if type(f) is not Pi05TorchFrontendThor or not f.use_fp8:
            raise ValueError("Incorrect native FlashRT baseline frontend")
        model.set_prompt(queries[0].instruction)
        calibrated = time.perf_counter()
        model.calibrate([pi05_observation(q) for q in queries],percentile=99.9,verbose=False)
        torch.cuda.synchronize()
        timing["native_calibration_s"] = time.perf_counter()-calibrated
        if not f._real_data_calibrated or (tuple(f._g_noise.shape),f.steps,f.num_views)!=((10,32),10,2):
            raise ValueError("The FlashRT observation or ten-step shape changed")
        memory = {"stock_calibrated_with_temporary_weights":snapshot()}
        cal = read(run/"config/router.json")
        with np.load(run/"config/mlp-weights.npz",allow_pickle=False) as network:
            mlp = np.concatenate([network[k].astype(np.float32).ravel() for k in ("w1","b1","w2")])
        router = LiveRouter(run,dense,f,loader.projections,old_widths,(mlp,cal["scales"],cal["bias"]))
        if isinstance(dense,LivePrimary):
            save(out/"primary-sidecar-arena.json",dense.compact_sidecar())
        gc.collect()
        torch.cuda.empty_cache()
        memory["stock_weight_arrays_released"] = snapshot()
        shapes = {({"vision":512,"prefix":f.Se,"action":10}[w.stage],w.n,w.k) for w in loader.projections.values()}
        reshape_fixed_geometry(dense,shapes,dispatch)
        save(out/"2sm-dispatch.json",dispatch)
        save(out/"visual-tail-validation.json",dense.visual_tail.qualify(dense,shapes))
        visual = dense.visual_tail.qualify_compact(dense)
        save(out/"visual-up-validation.json",visual)
        if not visual["qualified"]:
            raise ValueError("Exact visual Up fails the original FP16/FP8 producer reference")
        dense.prepare_extended(loader.projections)
        if "minor-tune" in options:
            save(out/"minor-pack-autotune.json",dense.bind_minor(run))
        save(out/"pack-tile-validation.json",dense.tiling_check)
        save(out/"prefix-pack-tuning.json",dense.prefix_proof)
        save(out/"prefix-window-validation.json",dense.projection_proof)
        if isinstance(dense,LivePrimary):
            proof = dense.proof()
            if len(proof["banks"])!=(115 if vision_bank else 34) or any(
                set(w["bitwise"])!=set(WIDTHS) or not all(w["bitwise"].values()) for w in proof["banks"]
            ):
                raise ValueError("W8 primary does not have complete four-depth byte proof")
            save(out/"single-bank-validation.json",proof)
            if vision_bank:
                save(out/"vision-primary-config.json",vision_bank.proof())

        backends = {}
        nvfp4_weight_scratch = 0
        if "nvfp4" in options or "nvfp4-vision" in options or palette:
            from live_nvfp4 import qualify_backends
            if not palette and schedule!="band4limit":
                raise ValueError("The generic NVFP4 qualification uses the canonical banded layout")
            stages = ("prefix",) if palette else ("vision","prefix") if "nvfp4" in options else ("vision",)
            backends, proof = qualify_backends(run,out,dense,f,loader.projections,stages,palette)
            save(out/"nvfp4-qualification.json",proof)
            nvfp4_weight_scratch = proof.get("vision",{}).get("weight_scratch_bytes",
                                  proof.get("vision",{}).get("reusable_scratch_bytes",0))
        w2_bytes = 0
        if palette and isinstance(dense,LivePrimary):
            retained = dense.retain_w2_digits(backends.get("prefix"))
            if retained:
                w2_bytes = retained.storage.nbytes
                save(out/"w2-digit-arena.json",retained.metadata())
            gc.collect()
            torch.cuda.empty_cache()

        def use_nvfp4(stage,layer,width):
            backend = backends.get(stage)
            return backend is not None and backend.uses_nvfp4(layer,width)

        tm = StageEvents()
        with ExitStack() as contexts:
            contexts.enter_context(tm.wrap(f,routed=True))
            contexts.enter_context(dense.compact_capture(router))
            for backend in backends.values():
                contexts.enter_context(backend.capture(router))
            contexts.enter_context(rope.capture(router))
            contexts.enter_context(dense.visual_tail.capture(router))
            router.capture_pipeline()
        if len(tm.count)!=6 or any(n!=1 for n in tm.count.values()):
            raise ValueError(f"Unexpected native stage timing events {tm.count}")
        timing["ready_to_replay_s"] = time.perf_counter()-start
        save(out/"initialization.json",timing)
        selected = [dict(slot=s,stage=stage,layer=l,width=w)
                    for stage,base,count in (("vision",0,27),("prefix",27,18))
                    for l,s in enumerate(range(base,base+count)) for w in WIDTHS if use_nvfp4(stage,l,w)]
        save(out/"capture.json",dict(
            graphs=[{"slots":g.seen,"top_level_nodes":g.nodes.value} for g in router.graphs],
            allowed_widths={s:list(WIDTHS) for s in range(SLOT_COUNT)},
            widths_available_by_slot={s:list(WIDTHS) for s in range(SLOT_COUNT)},
            no_additional_resident_gate_up_copy=True,
            source_bytes=sum(w.bytes() for w in loader.projections.values())+
                         (dense.proof()["total_side_bytes"] if isinstance(dense,LivePrimary) else 0)+
                         (vision_bank.bytes() if vision_bank else 0)+w2_bytes,
            additional_exact_w2_digit_bytes=w2_bytes,
            primary_bank_layers=sorted(dense.eligible) if isinstance(dense,LivePrimary) else [],
            vision_primary_bank_layers=sorted(vision_bank.layers) if vision_bank else [],
            transcode_scratch_bytes=dense.weight_scratch.nbytes,workspace_bytes=dense.workspace.nbytes,
            lookahead_scratch_bytes=dense.second.nbytes,ephemeral_prefix_scratch_bytes=dense.extra_scratch(),
            nvfp4_weight_scratch_bytes=nvfp4_weight_scratch,
            ten_row_executor="packed_a16",vision_up_capture_launches=dense.visual_tail.capture_launches,
            gate_bands=dense.bands,pack_cta_cap=dense.cta_cap,compact_store=dense.compact_gate.store,
            nvfp4_selected=selected,precision_changed=bool(selected)))

        def replay(index, force=None, timed=False):
            if force is None or isinstance(force,int):
                router.force.fill_(-1 if force is None else force//2-1)
            else:
                router.force.copy_(router.locked[index])
            router.picked.fill_(-1)
            router.executed.fill_(-1)
            torch.cuda.synchronize()
            if timed:
                tm.start()
            wall_start = time.perf_counter_ns()
            query = queries[index]
            action = invoke_with_noise(model,query).copy()
            torch.cuda.synchronize()
            wall = (time.perf_counter_ns()-wall_start)/1e6
            validate_action(query,action,(10,7))
            picked,executed = cpu_route(router)
            expected = None if force is None else [force]*SLOT_COUNT if isinstance(force,int) else force
            if expected is not None and picked!=expected:
                raise ValueError(("Incorrect forced CUDA branch",force,picked))
            unseen = [s for s in VLM_SLOTS if picked[s] not in known[s]]
            nvfp4_slots = [s for s in VLM_SLOTS if use_nvfp4(*slot_identity(s),picked[s])]
            row = dict(index=index,query=query.id,picked=picked,executed=executed,
                       unseen_vision_prefix_slots=unseen,nvfp4_vision_prefix_slots=nvfp4_slots,
                       unseen_same_depth_fallback_slots=[s for s in unseen if s not in nvfp4_slots])
            if timed:
                row.update(wall_ms=wall,**tm.values())
            return row,action

        # First prove every physical branch using separate, synchronized Graph replays.
        for width in WIDTHS:
            replay(0,width)
        passes,actions,intervals,_,launches = collect_profile(out,"forced",replay,
            [(0,width) for width in WIDTHS],known,use_nvfp4)
        coverage = [row for row in intervals if row["slot"] in VLM_SLOTS]
        if len({(row["slot"],row["requested_width"]) for row in coverage})!=180:
            raise ValueError("Forced proof did not cover every vision and prefix width")
        save(out/"forced-coverage.json",dict(trace="forced-trace.json.gz",graph_replays=launches,
                                            scope="All 45 vision/prefix slots 脳 four CUDA switch arms",
                                            slots=coverage,action_slots=[r for r in intervals if r["stage"]=="action"]))
        np.save(out/"forced-actions.npy",np.stack(actions),allow_pickle=False)
        # Clear force before warming or measuring. Every replay clears stale audit output.
        for _ in range(3):
            for i in range(len(queries)):
                replay(i)
        gc.collect()
        torch.cuda.empty_cache()
        memory["warmed_trimmed"] = snapshot()
        torch.cuda.reset_peak_memory_stats()
        rows,observed,actions = [],[],[]
        for rep in range(manifest["repetitions"]):
            for i in range(len(queries)):
                data,action = replay(i,timed=True)
                routes = {k:data.pop(k) for k in ("picked","executed","unseen_vision_prefix_slots",
                                                  "nvfp4_vision_prefix_slots","unseen_same_depth_fallback_slots")}
                rows.append(dict(rep=rep,**data))
                observed.append(dict(rep=rep,index=i,query=data["query"],**routes))
                actions.append(action)
        memory["replay_peak"] = snapshot()
        save(out/"memory.json",memory)
        save(out/"route-live.json",dict(force_enabled=False,observed=observed))
        save(out/"route-proof.json",[dict(query=row["query"],widths=row["picked"])
                                      for row in observed if row["rep"]==0])
        np.save(out/"actions.npy",np.stack(actions),allow_pickle=False)
        with (out/"samples.csv").open("w",newline="") as f_csv:
            writer = csv.DictWriter(f_csv,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        _,_,intervals,kernels,launches = collect_profile(out,"graph",replay,
            [(i,None) for i in (0,2,4,6)],known,use_nvfp4)
        save(out/"route-live-profile.json",dict(force_enabled=False,slots=intervals))
        save(out/"graph-evidence.json",dict(graph_replays=launches,kernels=dict(kernels),
                                            trace="graph-trace.json.gz",branch_markers=len(intervals)))
        unseen = [x for row in observed for x in row["unseen_vision_prefix_slots"]]
        stat = dict(status="PASS",mode=mode,n=len(rows),physical_graph_replays=launches,
                    fixture_sha256=manifest["archive_sha256"],torch=str(torch.__version__),
                    checkpoint=str(checkpoint),fa4=fa4_backend.status(),forced_d_routes=False,
                    live_d_routes=True,unique_unseen_slots=len(set(unseen)),unseen_width_calls=len(unseen),
                    precision_changed=bool(selected),nvfp4_selected_branches=len(selected),
                    latency_ms={f"p{p}":float(np.percentile([r["wall_ms"] for r in rows],p)) for p in (10,50,90,95)},
                    stages_p50_ms={field:float(np.median([r[field] for r in rows]))
                                   for field in ("vision_ms","prefix_ms","action_ms")},
                    dense_2sm_kernels_in_profile=sum(n for k,n in kernels.items() if kernel_class(k)=="e4m3_2sm_gemm"),
                    packed_action_kernels_in_profile=sum(n for k,n in kernels.items() if kernel_class(k)=="packed_a16_gemm"),
                    nvfp4_kernels_in_profile=sum(n for k,n in kernels.items() if kernel_class(k)=="nvfp4_gemm"))
        if stat["packed_action_kernels_in_profile"]!=4*720:
            raise ValueError("Expected all 18 脳 4 脳 10 packed action projections per query")
        save(out/"status.json",stat)
        print(json.dumps(stat),flush=True)
        for graph in router.graphs:
            graph.close()
