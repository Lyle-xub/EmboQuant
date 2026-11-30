"""Paired fixed, scheduled and live CUDA-conditional MoBiQuant routes."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

from pi05_dynamic_consumer_bank import Consumer, DynamicBank, WIDTHS
from release_stages import bind_action_consumers, bind_decoder
from pi05_uniform_w4a4_fused import STAGES, SplitKV, full, load_model
from pi05_w4a4_chain import SCALES
from rtx_pi05 import ConditionalBackend, ConditionalGraph


FIXED, SCHEDULED, MATCHED, ROUTED = "fixed-w4", "scheduled-depth", "matched-no-router", "live-router"
ARMS = (FIXED, SCHEDULED, MATCHED, ROUTED)
STEPS = (8, 6, 4, 2, 2, 2, 4, 4, 6, 8)
LAYERS = (("vision", "_vision_layer", "vision_x", 27), ("prefix", "_encoder_layer", "encoder_x", 18))
SLOTS = tuple((stage, i) for stage, _, _, count in LAYERS for i in range(count)) + tuple(("action",i) for i in range(10))


class Router:
    def __init__(self, runtime, library):
        self.runtime, self.bank, self.pipe = runtime, runtime.bank, runtime.pipe
        self.stream = runtime.stream.cuda_stream
        self.api = ConditionalBackend(library)
        self.score = torch.empty(len(SLOTS), device="cuda")
        self.diagnostic = torch.empty((len(SLOTS),8), device="cuda")
        self.desired = torch.empty(len(SLOTS), device="cuda", dtype=torch.int32)
        self.executed = torch.empty_like(self.desired)
        self.forced = torch.full((1,), -1, device="cuda", dtype=torch.int32)
        self.handler = self.fixed
        self.visits = 0
        self.install()

    def install(self):
        pipe = self.pipe
        for stage, method, buffer, _ in LAYERS:
            setattr(pipe, method, self.wrap(stage, getattr(pipe,method), pipe.bufs[buffer]))
        bind_decoder(pipe, self.action_step)

    def wrap(self, stage, original, buffer):
        def run(*args, **kwargs):
            layer = args[0] if args else kwargs["i"]
            return self.visit(stage, layer, buffer, lambda: original(*args, **kwargs))
        return run

    def action_step(self, step, enc_seq, rows, stream):
        pipe, bank = self.pipe, self.bank
        buffers = pipe.bufs

        def stack():
            for layer in range(18):
                pipe._decoder_layer(layer, step, enc_seq, rows, False, stream)
            bank.residual_norm.final_norm(buffers["decoder_x"].ptr.value, pipe._rms_ones_dec.ptr.value,
                                          pipe._style_slice_ptr("decoder_style_final", step),
                                          buffers["x_normed_buf"].ptr.value, buffers["gate_buf"].ptr.value,
                                          rows,1024,1.e-6,stream)

        return self.visit("action", step, buffers["decoder_x"], stack)

    def visit(self, stage, layer, tensor, call):
        slot = self.visits
        self.visits += 1
        if SLOTS[slot] != (stage, layer):
            raise ValueError("The grouped router layer sequence was altered")
        return self.handler(stage, layer, slot, tensor, call)

    def body(self, handler):
        self.handler, self.visits = handler, 0
        self.runtime.body((("compute",None),)*10, set())
        if self.visits != len(SLOTS) or self.bank.next_act is not None or self.bank.partial is not None or self.bank.residual_norm.pending is not None:
            raise ValueError("Incomplete 55-slot capture or live activation left after query")

    def select(self, stage, layer, width, call):
        residuals = getattr(self, "action_residuals", None)
        if residuals is not None and stage == "action":
            call = residuals.wrap(layer, call)
            if residuals.skips(layer):
                return call()
        self.bank.active = stage, layer, width
        try:
            if hasattr(self.bank,"enter_group"):
                self.bank.enter_group(stage,layer)
            result = call()
            if hasattr(self.bank,"leave_group"):
                self.bank.leave_group()
            return result
        finally:
            self.bank.active = None

    def fixed(self, stage, layer, slot, tensor, call):
        return self.select(stage,layer,4,call)

    def scheduled(self, stage, layer, slot, tensor, call):
        return self.select(stage,layer,STEPS[layer] if stage == "action" else None,call)

    def identical(self, route):
        def run(stage, layer, slot, tensor, call):
            return self.select(stage,layer,int(route[slot]),call)
        return run

    def calibrate(self, archive, learned):
        def probe(stage, layer, slot, tensor, call):
            self.api("ir_probe", tensor.ptr.value, tensor.nbytes//2, self.score.data_ptr(), slot, self.stream)
            self.scheduled(stage,layer,slot,tensor,call)

        values = []
        rng = np.random.default_rng(2026112807)
        with np.load(archive, allow_pickle=False) as frames, np.load(learned, allow_pickle=False) as weights:
            for i in range(int(frames["n"])):
                self.runtime.feed(frames[f"img_{i}"], frames[f"wrist_{i}"], rng.standard_normal((10,32),dtype=np.float32))
                self.body(probe)
                self.runtime.read()
                values.append(self.score.cpu().numpy().copy())
            network = [weights[key].astype(np.float32).copy() for key in ("w1", "b1", "w2")]
        if len(values) != 8 or not np.isfinite(values).all():
            raise ValueError("Invalid independent router calibration")
        cuts = np.quantile(values,(.25,.50,.75),axis=0).T.astype(np.float32)
        scale = np.float32(1.) / np.maximum(np.square(cuts[:,1]),1.e-8)
        bias = np.concatenate((np.zeros((len(SLOTS),1),dtype=np.float32), -np.cumsum(np.square(cuts)*scale[:,None],axis=1)),axis=1)
        # The native helper indexes the bias table as flat [slot, choice].
        self.device_scales, self.bias = (torch.from_numpy(np.ascontiguousarray(a)).cuda() for a in (scale,bias))
        self.weights = torch.from_numpy(np.concatenate([v.ravel() for v in network])).cuda()
        self.network_host, self.bias_host = network, bias
        return dict(slots=SLOTS, scores=np.asarray(values).tolist(), cuts=cuts.tolist(), scales=scale.tolist(),
                    bias=bias.tolist(), archive_sha256=full.sbq.file_sha(archive), weights_sha256=full.sbq.file_sha(learned))

    def static_graph(self, handler):
        graph = self.runtime.graph_class()
        self.runtime.stream.synchronize()
        graph.begin_capture(self.runtime.raw)
        self.body(handler)
        graph.end_capture(self.runtime.raw)
        return graph

    def conditional_graph(self, audit=False):
        api, bank = self.api, self.bank
        graph = ConditionalGraph(api,self.stream,self.score,self.device_scales,self.desired,self.executed,self.forced)
        receipts = []

        def choose(stage, layer, slot, tensor, call):
            graph.stop()
            force_ptr=self.forced.data_ptr() + (4*slot if self.forced.numel()>1 else 0)
            children = api.lib.split_activation(graph.handle,tensor.ptr.value,tensor.nbytes//2,self.weights.data_ptr(),
                self.device_scales.data_ptr(),self.bias.data_ptr(),slot,self.desired.data_ptr(),
                self.diagnostic.data_ptr() if audit else None,force_ptr)
            initial = bank.next_act
            next_act = []
            for bits, child in zip(WIDTHS,children,strict=True):
                bank.next_act = initial
                bank.route_log = []
                graph.start_branch(child)
                self.select(stage,layer,bits,call)
                residuals = getattr(self, "action_residuals", None)
                if residuals is not None and stage == "action":
                    graph.stop_branch(slot,residuals.marker(layer,bits))
                elif audit:
                    graph.stop_branch(slot,bits)
                else:
                    api("ir_branch_stop",self.stream)
                record, bank.route_log = bank.route_log, None
                next_act.append(bank.next_act)
                expected = 72 if stage == "action" else 1 if stage == "prefix" and layer == 17 else 4
                if residuals is not None and stage == "action" and residuals.skips(layer):
                    expected = 0
                if len(record) != expected or any(v[2] != bits for v in record):
                    raise ValueError((stage,layer,bits,record))
                if bank.partial is not None or bank.residual_norm.pending is not None:
                    raise ValueError("Conditional branch left an unconsumed projection")
                low_operand = "historical Fragment BF16" if os.environ.get("QMQ_BACKEND") == "fragment" else "NVFP4"
                receipts.append(dict(slot=slot, bits=bits, projections=expected, operand=low_operand if bits <= 4 else "FP8"))
            if len(set(next_act)) != 1:
                raise ValueError("Precision routes have different output buffer layouts")
            graph.start()

        graph.start()
        self.body(choose)
        graph.instantiate()
        return graph, receipts


def get_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def run_set(args, *, on_release=None):
    from torch.profiler import ProfilerActivity, profile

    save = full.sbq.save
    source = args.run.parent
    archive = args.run/"inputs/requests.npz"
    manifest = get_json(archive.with_name("manifest.json"))
    if full.sbq.file_sha(archive) != manifest["archive_sha256"]:
        raise ValueError("Frozen LIBERO inputs changed")
    with np.load(archive,allow_pickle=False) as stored:
        data = dict(stored)
    model,bounds,ids,checkpoint = load_model(args.model_root,data)
    pipe = model.pipeline
    stream = torch.cuda.Stream()
    torch.cuda.synchronize()
    builds = args.run/"build/pi05"
    previous = source/"20261128-pi05-w4a4-residual-norm/arms/pi05/paired-v2"
    installed = get_json(source/"20261128-pi05-d2-uniform-w2/arms/pi05/paired-v1/installation.json")
    DynamicBank.archived = {(r["name"],r["layer"]):r["planes_sha256"] for r in installed["banks"]}
    physical = get_json(previous/"graph-proof.json")["capture"]["fused-o-down"]["physical_projected_calls"]
    route = get_json(source/"20261128-pi05-vlm-slice-fp8/arms/pi05/paired-v4/graph-proof.json")
    width_map = {(name,layer):bits for name,layer,step,bits,rows in route["capture"]["tiered-overlap"]["physical_projected_calls"] if step==-1}
    tuning = get_json(source/"20261128-pi05-all-skinny-w4a4/arms/pi05/paired-v1/tuning.json")
    ae = source/"20261128-pi05-ae-slice-tiered/build/libpi05_ae_tiered.so"
    events = source/"20261128-pi05-one-block-pdl/build-v3/libpi05_skinny_pdl.so"
    from flash_rt import flash_rt_kernels as fvk
    if checkpoint != get_json(previous/"actual-config.json")["checkpoint_sha256"]:
        raise ValueError("Checkpoint differs from the fixed W4 baseline")
    print("checkpoint and fixture verified",flush=True)

    with torch.cuda.stream(stream):
        use_shared_planes = os.environ.get("PI05_QG128_STREAM", "0") == "1"
        tile_ffn = os.environ.get("PI05_QG128_TILE_FFN", "0") == "1"
        gate_band = os.environ.get("PI05_QG128_GATE_BAND", "0") == "1"
        fragment = os.environ.get("QMQ_BACKEND") == "fragment"
        if fragment and not (use_shared_planes and gate_band and not tile_ffn):
            raise ValueError("The π0.5 Fragment path requires the shared two-band weight schedule")
        gate_epilogue = gate_band or os.environ.get("PI05_QG128_GATE_EPILOGUE", "0") == "1"
        prefix_opt = gate_epilogue or os.environ.get("PI05_QG128_PREFIX_OPT", "0") == "1"
        prefix_geglu = False
        extra_bank_args = {}
        bank_args = (pipe,fvk,builds/"libpi05_w4a4_fused.so",ae,events,builds/"libpi05_denoise_consumers.so")
        if use_shared_planes:
            from pi05_qg128_stream import QG128Bank
            if tile_ffn:
                from pi05_qg128_tile_ffn import TileFFNBank as QG128Bank
            elif prefix_opt:
                from pi05_qg128_prefix_opt import PrefixBank as QG128Bank
                if gate_band:
                    if fragment:
                        from pi05_qmq_fragment import QMQFragmentBank as QG128Bank
                    else:
                        from pi05_qg128_gate_band import BandBank as QG128Bank
                    extra_bank_args["band_lib"] = builds/"libpi05_qg128_gate_band.so"
                elif gate_epilogue:
                    from pi05_qg128_gate_epilogue import EpilogueBank as QG128Bank
                prefix_geglu = True
                extra_bank_args["prefix_lib"] = builds/"libpi05_qg128_prefix_geglu.so"
            QG128Bank.archived = DynamicBank.archived
            bank=QG128Bank(*bank_args,builds/"libpi05_qg128_stream.so",os.environ.get("PI05_QG128_PREFETCH", "0")=="1",
                           **extra_bank_args)
            bank.install_groups(physical)
        else:
            bank=DynamicBank(*bank_args)
        bank.original_bits, bank.mode = width_map, "selective-pdl"
        runtime=full.FullPointerQuery(model,bank,stream,bounds)
        full.configure_vision(model, prefix_geglu=prefix_geglu)
        full.install(model,bank)
        bind_action_consumers(pipe)
        pipe._split_kv = SplitKV(pipe,builds/"libpi05_denoise_consumers.so")
        pipe._split_kv.enabled=True
        pipe.gemm,pipe._w4a4_bank=bank,bank
        bank.prepare_native(bank.shapes_for([r for r in physical if r[0].startswith("decoder_")]),stream.cuda_stream)
        bank.prepare_alternates(stream.cuda_stream)
        bank.chosen={(r["rows"],r["n"],r["padded_k"]):r["selected"] for r in tuning if r["rows"]==10}
        if fragment:
            bank.direct_a16_scope = os.environ.get("QMQ_PI05_FRAGMENT_MODE", "joined")
            bank.style_fragment = True
        styles=full.prepare_styles(model,bank)
        if styles != get_json(previous/"graph-proof.json")["style"]:
            # JSON represents the projection receipts as arrays.
            if json.loads(json.dumps(styles)) != get_json(previous/"graph-proof.json")["style"]:
                raise ValueError("Mismatched fixed W4 time and norm projections")
        if bank.evidence != get_json(previous/"weight-source-proof.json"):
            raise ValueError("Canonical MoBiQuant prefix weights changed")
        save(args.out/"weight-source-proof.json",bank.evidence)
        if use_shared_planes:
            save(args.out/"transcode-checks.json",bank.check_transcodes())
            print("shared QG128 layouts qualified",bank.memory(),flush=True)
        else:
            print("resident formats ready",len(bank.alternates),flush=True)
        bank.chain=Consumer(bank,builds/"libpi05_w4a4_chain.so",builds/"libpi05_w4a4_residual_norm.so")
        scales=source/"20261128-pi05-w4a4-chain/arms/pi05/paired-v1/calibration-scales.json"
        scale_rows=get_json(scales)["scale_by_site"]
        bank.chain.scales=torch.tensor([scale_rows[name] for name in SCALES],device="cuda",dtype=torch.float32)
        if fragment:
            bank.install_direct_consumers()
            if pai_receipt := bank.verify_pai():
                save(args.out/"pai-consumer-check.json", pai_receipt)
        router=Router(runtime,builds/"librouter.so")
        allocated_after_load=torch.cuda.memory_allocated()
        for key in STAGES:
            setattr(pipe,key,bank.stamp(key,getattr(pipe,key)))
        for bits in WIDTHS:
            runtime.feed(*full.frozen_request(data,0));router.body(router.identical([bits]*len(SLOTS)));runtime.read()
            print("warmed W",bits,flush=True)
        calibration_archive=Path(__file__).parent/"calibration.npz"
        if full.sbq.file_sha(calibration_archive) != get_json(scales)["calibration_sha256"]:
            raise ValueError("Unexpected independent router calibration archive")
        calibration=router.calibrate(calibration_archive,Path(__file__).parent/"mlp-weights.npz")
        save(args.out/"router-calibration.json",calibration)

        if tile_ffn or prefix_opt:
            identity=dict(fixture_sha256=manifest["archive_sha256"],checkpoint_sha256=checkpoint,
                          router_sha256=full.sbq.file_sha(builds/"librouter.so"),scale_sha256=full.sbq.file_sha(scales))
            if tile_ffn:
                from pi05_qg128_tile_campaign import run_tile_campaign
                run_tile_campaign(args,router,data,manifest,ids,identity)
            elif gate_epilogue:
                from pi05_qg128_gate_epilogue import ARMS as epilogue_arms, BOTH as both_epilogues
                from pi05_qg128_prefix_opt import FUSED
                from pi05_qg128_tile_campaign import run_locked_campaign
                reference=source/("20261129-pi05-qg128-gate-epilogue/arms/pi05/paired-v3" if gate_band else
                                  "20261129-pi05-qg128-prefix-opt/arms/pi05/paired-v3")
                if any(get_json(reference/"actual-config.json")[k]!=v for k,v in identity.items()):
                    raise ValueError("The epilogue and separated GeGLU benchmark use different inputs or weights")
                frozen_scale=get_json(reference/"prefix-calibration.json")
                bank.prefix_scales=torch.tensor(frozen_scale["scale"],dtype=torch.float32,device="cuda")
                save(args.out/"prefix-calibration.json",frozen_scale)
                if not hasattr(fvk,"nvfp4_gemm_geglu_fold_fp4out") or not hasattr(fvk,"fp4_swiglu_even_col_compact_v2"):
                    raise ValueError("The native FlashRT NVFP4 epilogue entries are missing")
                bank.prefix_arm=FUSED
                if gate_band:
                    from pi05_qg128_gate_band import ARMS as band_arms
                    from pi05_qg128_gate_epilogue import A4
                    bank.epi_arm=A4
                    save(args.out/"band-checks.json",bank.check_bands())
                    runtime.feed(*full.frozen_request(data,0))
                    router.body(router.identical([4]*len(SLOTS)))
                    runtime.read()
                    bank.warm_bands(router,data,0)
                    details=dict(activation="native FP8 Gate/Up with band GeGLU only for W6/W8; full Down and the A4 epilogue",
                                 original_prefix_scales_sha256=full.sbq.file_sha(reference/"prefix-calibration.json"),
                                 extra_bf16_band_bytes=bank.band_bf16.nbytes)
                    if on_release is not None:
                        return on_release(router, data)
                    from pi05_reuse_campaign import run_reuse_campaign
                    run_reuse_campaign(args,router,data,manifest,ids,identity,details)
                    return
                save(args.out/"epilogue-tuning.json",bank.tune_epilogue())
                bank.epi_arm=both_epilogues
                for bits in WIDTHS:
                    runtime.feed(*full.frozen_request(data,0))
                    router.body(router.identical([bits]*len(SLOTS)))
                    if not np.isfinite(runtime.read()).all():
                        raise ValueError("Nonfinite action during epilogue warmup")
                details=dict(activation="native FlashRT A4 epilogue with compact, Triton A8 epilogue",
                             original_prefix_scales_sha256=full.sbq.file_sha(reference/"prefix-calibration.json"))
                run_locked_campaign(args,router,data,manifest,ids,identity,epilogue_arms,"epi_arm",details)
            else:
                from pi05_qg128_prefix_opt import ARMS as prefix_arms
                from pi05_qg128_tile_campaign import run_locked_campaign
                save(args.out/"prefix-calibration.json",bank.calibrate_ffn(router,calibration_archive))
                save(args.out/"geglu-check.json",bank.check_fp4_packet(stream.cuda_stream))
                save(args.out/"prefix-fp8-tuning.json",bank.tune_prefix_fp8())
                details=dict(activation="FP4 block scales and FP8 GeGLU output with frozen calibration",
                             extra_attention_workspace_bytes=sum(t.nbytes for pair in bank.attn_slots for t in pair),
                             prefix_geglu_sha256=full.sbq.file_sha(extra_bank_args["prefix_lib"]))
                run_locked_campaign(args,router,data,manifest,ids,identity,prefix_arms,"prefix_arm",details)
            return

        graphs,stamps={},{}
        def capture(arm,handler=None,audit=False):
            runtime.feed(*full.frozen_request(data,0))
            bank.stamps=timing=bank.create_timing()
            try:
                g,proof=router.conditional_graph(audit) if handler is None else (router.static_graph(handler),[])
            finally:
                bank.stamps=None
            return g,timing,proof

        graphs[FIXED],stamps[FIXED],_=capture(FIXED,router.fixed)
        graphs[SCHEDULED],stamps[SCHEDULED],_=capture(SCHEDULED,router.scheduled)
        witness,_,branch_proof=capture("routing-audit",audit=True)
        graphs[ROUTED],stamps[ROUTED],live_proof=capture(ROUTED)
        if branch_proof!=live_proof:
            raise ValueError("Audit and measured graphs differ in their branches")
        save(args.out/"branch-proof.json",dict(choices=branch_proof, audit_nodes=witness.nodes, measured_nodes=graphs[ROUTED].nodes))
        print("conditional graph ready",graphs[ROUTED].nodes,flush=True)
        # Query inputs are checked through the actual live router graph.
        if full.qualify(runtime,data,manifest,ids,graphs[ROUTED]) != get_json(previous/"inputs-read.json")["fused-o-down"]:
            raise ValueError("Actual camera, prompt or noise bytes changed")
        router.forced.fill_(1)
        old_fixed=full.run_query(runtime,graphs[FIXED],data,0)
        forced=full.run_query(runtime,witness,data,0)
        if not np.array_equal(forced,old_fixed) or not (router.executed.cpu().numpy()==4).all():
            raise ValueError("Forced W4 router did not reproduce the identical fixed W4 graph")
        router.forced.fill_(-1)
        receipt=[]
        graphs[MATCHED],stamps[MATCHED]=[],[]
        w1,b1,w2=router.network_host
        for index in range(len(manifest["observations"])):
            audited=full.run_query(runtime,witness,data,index)
            executed=router.executed.cpu().numpy().copy()
            audit_desired=router.desired.cpu().numpy().copy()
            features=router.diagnostic.cpu().numpy().copy()
            logits=np.maximum(features@w1.T+b1,0)@w2.T+router.bias_host
            reference=2*(1+logits.argmax(axis=1))
            live=full.run_query(runtime,graphs[ROUTED],data,index)
            desired=router.desired.cpu().numpy().copy()
            if not np.array_equal(executed,desired) or not np.array_equal(executed,reference) or not np.array_equal(audited,live):
                print("audit disagreement", index, "executed-vs-audit", np.flatnonzero(executed != audit_desired).tolist(),
                      "executed-vs-live", np.flatnonzero(executed != desired).tolist(), "CPU-vs-executed",
                      [(int(i), int(reference[i]), int(executed[i]), logits[i].tolist())
                       for i in np.flatnonzero(executed != reference)], "action error",float(np.abs(audited-live).max()),flush=True)
                save(args.out/"router-mismatch.json", dict(index=index,executed=executed.tolist(), audit=audit_desired.tolist(),
                     live=desired.tolist(),cpu=reference.tolist(),features=features.tolist(),logits=logits.tolist(),
                     audited_actions=audited.tolist(),live_actions=live.tolist()))
                raise ValueError("Router feature, decision, executed branch or actions disagree")
            g,e,_=capture(MATCHED,router.identical(executed))
            control=full.run_query(runtime,g,data,index)
            if not np.array_equal(control,live):
                raise ValueError(f"Same-route static control changed the actions of request {index}")
            graphs[MATCHED].append(g);stamps[MATCHED].append(e)
            receipt.append(dict(index=index,widths=desired.tolist(),executed=executed.tolist(),same_route_exact=True))
        save(args.out/"router-proof.json",dict(slots=SLOTS,requests=receipt, forced_w4_exact=True))
        if set(v for r in receipt for v in r["widths"])!=set(WIDTHS) or len({tuple(r["widths"]) for r in receipt})<2:
            raise ValueError("Router did not exercise all widths or vary over observations")
        print("matched routes verified",flush=True)

        def invoke(arm,index):
            g=graphs[arm][index] if arm==MATCHED else graphs[arm]
            return full.run_query(runtime,g,data,index)

        for index in range(8):
            for arm in ARMS:
                invoke(arm,index)
        samples=[]
        actions={arm: [] for arm in ARMS}
        for rep in range(manifest["repetitions"]):
            for index in range(8):
                shift=(rep+index)%len(ARMS)
                for arm in ARMS[shift:]+ARMS[:shift]:
                    stream.synchronize(); started=time.perf_counter_ns()
                    value=invoke(arm,index)
                    wall=(time.perf_counter_ns()-started)/1e6
                    if value.shape!=(10,7) or not np.isfinite(value).all():
                        raise ValueError("Unexpected action values")
                    timing=stamps[arm][index] if arm==MATCHED else stamps[arm]
                    a,b,c=bank.elapsed(timing)
                    actions[arm].append(value.copy())
                    samples.append(dict(arm=arm,rep=rep,index=index,wall_ms=wall,vision_ms=a,prefix_ms=b,decoder_ms=c))
        if not np.array_equal(actions[MATCHED],actions[ROUTED]):
            raise ValueError("Routed and static same-route actions differ during timing")
        order=[dict(arm=arm,index=i) for i in (0,2,4,6) for arm in ARMS]
        with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA]) as prof:
            for row in order: invoke(row["arm"],row["index"])
            stream.synchronize()
        if sum(p.count for p in prof.key_averages() if "GraphLaunch" in p.key)!=len(order):
            raise ValueError("Profiler missed CUDA Graph replays")
        prof.export_chrome_trace(str(args.out/"graph-trace.json.gz"))
        save(args.out/"profile-order.json",order)
        if use_shared_planes and os.environ.get("PI05_QG128_MATCH_ARCHIVE", "0")=="1":
            archived = source/"20261129-pi05-dynamic-router/arms/pi05/paired-v3"
            old_cfg=get_json(archived/"actual-config.json")
            if (old_cfg["fixture_sha256"],old_cfg["checkpoint_sha256"]) != (manifest["archive_sha256"],checkpoint):
                raise ValueError("The archived static routes used different inputs or weights")
            archive_routes = [r["widths"] for r in get_json(archived/"router-proof.json")["requests"]]
            matched = [capture("archived-matched",router.identical(route))[:2] for route in archive_routes]
            for index,(g,_) in enumerate(matched):
                full.run_query(runtime,g,data,index)
            archived_samples, archived_actions = [], []
            for rep in range(manifest["repetitions"]):
                for index,(g,e) in enumerate(matched):
                    stream.synchronize()
                    started=time.perf_counter_ns()
                    action=full.run_query(runtime,g,data,index)
                    wall=(time.perf_counter_ns()-started)/1.e6
                    vision,prefix,decoder=bank.elapsed(e)
                    archived_samples.append(dict(rep=rep,index=index,wall_ms=wall,vision_ms=vision,prefix_ms=prefix,decoder_ms=decoder))
                    archived_actions.append(action.copy())
            np.savez_compressed(args.out/"archived-route-actions.npz",actions=np.stack(archived_actions))
            save(args.out/"archived-route-matched.json",dict(archive_routes=archive_routes,samples=archived_samples))
    save(args.out/"samples.json",samples)
    np.savez_compressed(args.out/"actions.npz",**{k:np.stack(v) for k,v in actions.items()})
    config = dict(status="PASS",reuse=False,arms=ARMS,action_step_widths=STEPS,
         checkpoint_sha256=checkpoint,fixture_sha256=manifest["archive_sha256"],scale_sha256=full.sbq.file_sha(scales),
         router_sha256=full.sbq.file_sha(builds/"librouter.so"),quantization="resident NVFP4 W2/W4, FP8 W6/W8",
         resident_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
         allocated_after_load_bytes=allocated_after_load,
         extra_weight_bytes=sum(t.nbytes for site in bank.alternates.values() for t in site if isinstance(t,torch.Tensor))
                            + sum(t.nbytes for fragment in bank.fragments2.values() for t in fragment),
         n_per_arm=24, router_slots=len(SLOTS))
    if use_shared_planes:
        config.update(bank.memory(), quantization="single QG128 bank, NVFP4 W2/W4 and FP8 W6/W8 transient",
                      transcode_sha256=full.sbq.file_sha(builds/"libpi05_qg128_stream.so"))
    save(args.out/"actual-config.json",config)
    print({arm:{k:float(np.median([r[k] for r in samples if r["arm"]==arm])) for k in ("wall_ms","decoder_ms")} for arm in ARMS},flush=True)


def initialize_process():
    if torch.cuda.device_count()!=1 or torch.cuda.get_device_name()!="NVIDIA GeForce RTX 5090":
        raise ValueError("Expected one physical RTX 5090")
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    sys.path.insert(0,os.environ["PI05_PLANES_ROOT"])


class Pi05Session:
    def __init__(self, router, data, run, arm):
        from pi05_qg128_gate_band import TWO
        from pi05_reuse_campaign import ActionResiduals
        from sbq_reuse import ResidualSchedule

        self.router = router
        self.runtime = router.runtime
        self.prompt = str(data["instruction"][0])
        self.rng = np.random.default_rng()
        self.arm = arm
        self.router.bank.band_arm = TWO
        if arm == "D1":
            self.fixture = data
            anchor = run.parent / "20261129-pi05-qg128-gate-band/arms/pi05/paired-v2/actual-config.json"
            self.routes = np.asarray(get_json(anchor)["forced_routes"], dtype=np.int32)
            if self.routes.shape != (len(data["instruction"]), len(SLOTS)) or not np.isin(self.routes, WIDTHS).all():
                raise ValueError("Invalid archived π0.5 route plan")
            self.action_slots = [i for i, (stage, _) in enumerate(SLOTS) if stage == "action"]
            self.schedule = ResidualSchedule((), range(6), (24, 24))
            self.graphs = {}
            self.previous = None
            self.index = 0
            self.router.forced = torch.empty(len(SLOTS), dtype=torch.int32, device="cuda")
            self.router.action_residuals = ActionResiduals(self.runtime, run / "build/pi05/libflashrt_slice_residual.so")
        else:
            self.router.action_residuals = ActionResiduals(self.runtime)
            self.runtime.feed(*full.frozen_request(data, 0))
            self.runtime.stream.synchronize()
            self.graph, _ = self.router.conditional_graph(audit=True)

    def set_prompt(self, instruction):
        if instruction != self.prompt:
            raise ValueError("The released RTX π0.5 policy uses its calibrated instruction")

    def _locked_route(self, front, wrist, noise, state, route):
        if route is None and state is not None:
            for i, archived in enumerate(self.fixture["state"]):
                if (np.array_equal(state, archived.astype(np.float32))
                        and np.array_equal(front, self.fixture["front224"][i])
                        and np.array_equal(wrist, self.fixture["wrist224"][i])
                        and np.array_equal(noise, self.fixture["noise_pi05"][i])):
                    return self.routes[i]
        if route is None:
            raise ValueError("π0.5 D1 requires its exact frozen request or an explicit 55-slot route of widths 2, 4, 6 or 8")
        route = np.asarray(route)
        if route.shape != (len(SLOTS),) or route.dtype.kind not in "iu" or not np.isin(route, WIDTHS).all():
            raise ValueError("π0.5 D1 route must contain 55 integer widths from 2, 4, 6, 8")
        return route.astype(np.int32)

    def _reuse(self, front, wrist, noise, state, sequence, frame, route):
        from pi05_reuse_campaign import marker

        if frame is not None and (not isinstance(frame, (int, np.integer)) or frame < 0):
            raise ValueError("π0.5 frame must be a nonnegative integer")
        state = None if state is None else np.asarray(state, dtype=np.float32)
        if state is not None and (state.shape != (8,) or not np.isfinite(state).all()):
            raise ValueError("π0.5 expects a finite eight-component state for D1 reuse")
        route = self._locked_route(front, wrist, noise, state, route)
        self.schedule.widths = tuple(int(route[i]) for i in self.action_slots)
        contiguous = (self.previous is not None and sequence is not None and state is not None and frame is not None
                      and sequence == self.previous[0] and frame == self.previous[1] + 1)
        meta = {"sequence": 0, "frame": 0 if frame is None else int(frame), "sequence_start": not contiguous}
        signature, events, _, needed, pending = self.schedule.begin(
            True, 0, self.index, meta, (front, wrist), () if state is None else state,
        )
        key = signature, frozenset(needed)
        self.runtime.feed(front, wrist, np.ascontiguousarray(noise))
        if key not in self.graphs:
            residuals = self.router.action_residuals
            residuals.plan, residuals.needed = key
            self.runtime.stream.synchronize()
            self.graphs[key], _ = self.router.conditional_graph(audit=True)
        self.router.forced.copy_(torch.from_numpy(route // 2 - 1))
        self.graphs[key].replay(self.runtime.raw)
        actions = self.runtime.read()
        expected = [marker(event["route"], event["bits"]) for event in events]
        if (not np.array_equal(self.router.desired.cpu().numpy(), route)
                or not np.array_equal(self.router.executed.cpu().numpy()[self.action_slots], expected)
                or actions.shape != (10, 7) or not np.isfinite(actions).all()):
            raise RuntimeError("π0.5 D1 physical route or output differs from its requested schedule")
        self.schedule.commit(pending)
        self.previous = (sequence, int(frame)) if state is not None and frame is not None else None
        self.index += 1
        return actions

    @torch.inference_mode()
    def infer(self, observation, instruction=None, *, state=None, initial_noise=None, sequence=None, frame=None, route=None):
        prompt = instruction if instruction is not None else observation.get("instruction", observation.get("prompt"))
        if prompt is not None:
            self.set_prompt(prompt)
        front = np.asarray(observation["image"])
        wrist = np.asarray(observation["wrist_image"])
        if any(image.shape != (224, 224, 3) or image.dtype != np.uint8 for image in (front, wrist)):
            raise ValueError("π0.5 expects two 224×224 RGB uint8 images")
        if initial_noise is None:
            initial_noise = observation.get("noise")
        if initial_noise is None:
            noise = self.rng.standard_normal((10, 32), dtype=np.float32)
        else:
            noise = np.asarray(initial_noise, dtype=np.float32)
            if noise.shape == (1, 10, 32):
                noise = noise[0]
            if noise.shape != (10, 32) or not np.isfinite(noise).all():
                raise ValueError("π0.5 expects finite initial noise with shape (10, 32)")
        with torch.cuda.stream(self.runtime.stream):
            if self.arm == "D1":
                try:
                    actions = self._reuse(front, wrist, noise, observation.get("state", state), sequence, frame, route)
                except Exception:
                    self.schedule.reset()
                    self.previous = None
                    raise
            else:
                if route is not None:
                    raise ValueError("π0.5 D2 SDK takes its live route; route= is for D1")
                self.router.forced.fill_(-1)
                self.runtime.feed(front, wrist, np.ascontiguousarray(noise))
                self.graph.replay(self.runtime.raw)
                actions = self.runtime.read()
        if actions.shape != (10, 7) or not np.isfinite(actions).all():
            raise RuntimeError("π0.5 did not return a finite (10, 7) action chunk")
        return {"actions": actions}


@torch.inference_mode()
def load_session(spec):
    arm = spec.get("arm", "D2")
    if arm not in ("D1", "D2") or spec.get("num_views", 2) != 2:
        raise ValueError("The RTX π0.5 SDK supports two-camera QMQ D1 and D2")
    model_root = Path(os.environ["QMQ_PI05_MODEL_ROOT"]).resolve(strict=True)
    weights = (model_root / "downloads/pi05").resolve(strict=True)
    checkpoint = Path(spec["checkpoint"]).resolve(strict=True)
    if checkpoint not in (weights, (weights / "model.safetensors").resolve(strict=True)):
        raise ValueError(f"Select the checkpoint exported for the matched π0.5 runtime: {weights}")
    initialize_process()
    out = Path(spec["work_dir"]) / "pi05-prepare"
    out.mkdir()
    args = SimpleNamespace(run=Path(spec["run"]), out=out, model_root=model_root)
    return run_set(args, on_release=lambda router, data: Pi05Session(router, data, args.run, arm))


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("run","out","model_root"): parser.add_argument(name,type=Path)
    args=parser.parse_args()
    initialize_process()
    run_set(args)


if __name__=="__main__":
    main()
