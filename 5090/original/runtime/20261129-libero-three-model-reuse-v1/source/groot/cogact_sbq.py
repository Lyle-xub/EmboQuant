"""Run West's whole-query CogACT FlashRT frontend on the frozen LIBERO requests."""

import argparse
from contextlib import ExitStack,nullcontext
from dataclasses import dataclass
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
import re
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch

from cogact import (CODE, UNNORM, digest, load_policy, load_requests, measure,
                    protocol, sha, trace_replay, write)
from flash_rt.core.interop_graph import StageGraph
from flash_rt.models.cogact.pipeline import CogACTPipeline
from flash_rt.models.cogact.slice_dit import install_policy_stages


WEST = CODE / "experiments/current/west-a16-matched-side-20261128"
PIPELINE_SHA = "44a2c93ca5193b4357a20abda4f2bb290438763c24e0b53d814c26b4aaffe732"
FROZEN_INPUT_SHA = "cf339eb3536d32fccc42bea3ac484b0f5c2f3edb571cb13167f053e3a9ef9c5f"
STEPS = (8, 6, 6, 4, 4, 2, 2, 4, 6, 8)
CHUNK_STEPS = 6
OBSERVATION_LIMIT = 0.10
STATE_LIMIT = 0.35


@dataclass(frozen=True)
class Source:
    residual: torch.Tensor
    rep: int
    sequence: str
    query: int
    step: int
    bits: int


class ReuseController:
    """Use the archived observation gate and consume only computed residuals."""

    def __init__(self, enabled, widths):
        self.enabled = enabled
        self.widths = widths
        self.last_request = None
        self.bank = {}

    def plan(self, request, rep):
        meta, _, image, state, _ = request
        if not self.enabled:
            return ("compute",) * len(self.widths), {}, None

        miniature = image[::12, ::16, :3].astype(np.float32) / 255.0
        preceding = (rep, meta["sequence"], meta["query"] - 1, meta["instruction"],
                     meta["frame"] - meta["stride"])
        adjacent_query = self.last_request is not None and self.last_request[0] == preceding
        if not adjacent_query:
            self.bank.clear()
        distances = None
        if adjacent_query:
            _, previous_image, previous_state = self.last_request
            distances = [float(np.abs(miniature - previous_image).mean()),
                         float(np.abs(state - previous_state).max())]
        self.last_request = ((rep, meta["sequence"], meta["query"], meta["instruction"], meta["frame"]),
                             miniature, state)
        gate = distances is not None and distances[0] <= OBSERVATION_LIMIT and distances[1] <= STATE_LIMIT

        plan, sources = [], {}
        for step, bits in enumerate(self.widths):
            cached = self.bank.get(step) if gate else None
            if cached is not None:
                assert (cached.rep, cached.sequence, cached.query, cached.step, cached.bits) == (
                    rep, meta["sequence"], meta["query"] - 1, step, bits)
                plan.append("chunk")
                sources[step] = cached
            elif step and self.widths[step - 1] == bits and plan[-1] == "compute":
                plan.append("step")
            else:
                plan.append("compute")
        return tuple(plan), sources, distances

    def publish(self, request, rep, residuals):
        meta = request[0]
        self.bank = {step: Source(tensor, rep, meta["sequence"], meta["query"], step, self.widths[step])
                     for step, tensor in residuals.items()}


class PairedCogACTPipeline(CogACTPipeline):
    """Keep West's prefix, time tables and DDIM in one device Graph per route."""

    def __init__(self, core, state, native_port=None):
        super().__init__(core, STEPS, state)
        self.capture_times = []
        self.port=native_port
        self.routing=None
        self.audit_graphs=[]
        self.audit_by_key={}
        self.use_audit=False
        self.repeat_probe=os.environ.get("QG128_PORT_REPEAT_PROBE")=="1"
        self.probe_values={}
        self.measure_denoise=bool(os.environ.get("QG128_DENOISE_MODE")) and os.environ.get("QG128_DENOISE_TIMING","1")=="1"
        self.denoise_clocks={}
        self.capture_clock=None
        self.last_clock=None
        self.prefix_timer=os.environ.get("QG128_COGACT_PREFIX_EVENTS", "")
        self.measure_prefix=self.prefix_timer in ("1","timer")
        self.capture_prefix_clock=None
        self.prefix_clocks={}
        self.last_prefix_clock=None
        if self.port is not None and self.port.routed:
            self.install_router()
        if self.port is not None and self.port.fused:
            from qg128_port_model_fusions import cogact_fusions
            cogact_fusions(self)

    def install_router(self):
        groups=[]
        depth_groups=[]
        for name,module in self.core.named_modules():
            if not (re.fullmatch(r"vlm\.vision_backbone\.(dino|siglip)_featurizer\.blocks\.\d+",name)
                    or re.fullmatch(r"vlm\.llm_backbone\.llm\.model\.layers\.\d+",name)):
                continue
            projections=[r for r in self.port.layers if r["name"].startswith(name+".")]
            if not projections:
                raise ValueError(f"No archived width for {name}")
            bit=projections[0]["bits"][0]
            direct=(self.port.device_depth and bit>=6 and len(projections)==4
                    and ".siglip_featurizer." not in name and all(r["bits"]==[bit] for r in projections))
            origin=module.forward
            def routed(*args,_name=name,_bit=bit,_origin=origin,_direct=direct,**kwargs):
                if self.routing is None:
                    return _origin(*args,**kwargs)
                x=args[0] if args else kwargs["hidden_states"]
                capture=self.routing.transcode if _direct else self.routing.split
                return capture(_name,x,_bit,lambda:_origin(*args,**kwargs))
            module.forward=routed
            groups.append(name)
            if direct:
                depth_groups.append(name)
        if len(groups)!=83:
            raise ValueError(("Expected 51 vision and 32 language blocks",groups))
        if self.port.device_depth and len(depth_groups)!=29:
            raise ValueError(("Expected 29 all-FP8 port-backed blocks",depth_groups))

    def blocks(self,h):
        prior=self.state.current
        if self.port is not None and self.port.hybrid_action and self.port.active_width is not None:
            self.state.current=STEPS.index(self.port.active_width)
        try:
            if getattr(self,"port_blocks",None) is not None:
                return self.port_blocks(h)
            for block in self.net.blocks:
                h=block(h)
        finally:
            self.state.current=prior
        return h

    def save_probe(self,label,tensor):
        if self.repeat_probe:
            if label not in self.probe_values:
                self.probe_values[label]=torch.empty_like(tensor)
            self.probe_values[label].copy_(tensor)

    def compute(self, names, pixels, tokens, noise, plan, chunk_in, retain):
        self.record_prefix(0)
        self.state.current = -1
        if self.port is not None:
            self.port.weight_action=False
        z = self.condition(names, pixels, tokens).to(dtype=self.net.positional_embedding.dtype)
        self.save_probe("prefix",z)
        if self.port is not None:
            self.port.enter_weight_action()
        if self.capture_clock:
            self.capture_clock[0].record()
        conditions = torch.cat((z, self.net.z_embedder.uncondition.unsqueeze(0)), dim=0)
        cond_by_width, residuals = {}, {}
        previous = None
        x = noise
        for step, (t, ra, rb, ca, cb) in enumerate(self.steps):
            self.state.current = step
            bits = self.depths[step]
            if bits not in cond_by_width:
                cond_by_width[bits] = self.net.z_embedder(conditions, False)
            xa = self.net.x_embedder(torch.cat((x, x), dim=0))
            h = torch.cat((t + cond_by_width[bits], xa), dim=1) + self.net.positional_embedding
            if step==0:
                self.record_prefix(1)
            route = plan[step]
            if route == "compute":
                initial = h
                if self.routing is None:
                    h=self.blocks(h)
                else:
                    h=self.routing.split(f"denoise.{step}",h,bits,lambda:self.blocks(h))
                need_step = step + 1 < len(plan) and plan[step + 1] == "step"
                previous = h - initial if need_step or step in retain else None
                if step in retain:
                    residuals[step] = previous
            elif route == "step":
                if previous is None:
                    raise ValueError("Adjacent reuse requires a computed previous-step residual")
                h = h + previous
                previous = None
            elif route == "chunk":
                h = h + chunk_in[step]
                previous = None
            else:
                raise ValueError(route)
            eps = self.net.final_layer(h)[:, 1:, :7]
            guided = eps[1:] + 1.5 * (eps[:1] - eps[1:])
            x0 = ra * x - rb * guided
            rederived = (ra * x - x0) / rb
            x = x0 * ca + cb * rederived
            self.save_probe(f"step_{step}",x)
        if self.capture_clock:
            self.capture_clock[1].record()
        return x, residuals

    def device(self, names, pixels, tokens, noise, plan, sources, retain):
        if noise.shape != (1, 16, 7) or noise.dtype != torch.float32:
            raise ValueError("SBQ requires the full frozen 16×7 FP32 initial noise")
        values = (*pixels, tokens, noise)
        outer = torch.cuda.current_stream()
        shapes = tuple((tuple(value.shape), value.dtype, value.device) for value in values)
        key = (names, shapes, plan, retain, outer.cuda_stream)
        if self.port is not None and self.port.routed:
            return self.device_routed(key,values,names,plan,outer)
        if key not in self.entries:
            started = time.perf_counter()
            stream = torch.cuda.Stream()
            stream.wait_stream(outer)
            prefetch=None
            with torch.cuda.stream(stream):
                static = tuple(value.clone() for value in values)
                incoming = {step: source.residual.clone() for step, source in sources.items()}

                def calculate():
                    return self.compute(names, static[:-2], static[-2], static[-1], plan, incoming, retain)

                if self.port is not None and self.port.prefetch:
                    prefetch=self.port.discover_weights(calculate)
                else:
                    calculate()
                calculate()
            outer.wait_stream(stream)
            graph = StageGraph(self.graph_stats)
            executed = []
            with ExitStack() as hooks:
                if self.port is not None and self.port.fused and (not self.port.hybrid_action or self.port.action_chain):
                    self.fused_capture_blocks=executed
                    hooks.callback(setattr,self,"fused_capture_blocks",None)
                else:
                    for index, block in enumerate(self.net.blocks):
                        def trace_block(module, inputs, block_index=index):
                            executed.append((self.state.current, block_index))
                        hooks.callback(block.register_forward_pre_hook(trace_block).remove)
                if self.measure_denoise:
                    self.denoise_clocks[key]=tuple(torch.cuda.Event(enable_timing=True,external=True) for _ in range(2))
                self.capture_clock=self.denoise_clocks.get(key)
                try:
                    with torch.cuda.graph(graph, stream=stream),(
                            prefetch.active() if prefetch else nullcontext()):
                        output = calculate()
                finally:
                    self.capture_clock=None
            stream.synchronize()
            expected = [(step, block) for step, route in enumerate(plan) if route == "compute"
                        for block in range(len(self.net.blocks))]
            if executed != expected:
                raise RuntimeError(f"Captured DiT stack calls differ from route {plan}")
            self.entries[key] = (graph, static, incoming, output)
            self.capture_times.append(dict(route=list(plan), retain=list(retain),
                                           captured_block_calls=executed,
                                           graph_nodes=self.graph_stats["nodes"][-1],
                                           capture_preparation_s=time.perf_counter() - started))
        graph, static, incoming, output = self.entries[key]
        for dst, src in zip(static, values, strict=True):
            dst.copy_(src)
        if set(incoming) != set(sources):
            raise ValueError("Replay input residuals differ from captured route")
        for step, source in sources.items():
            incoming[step].copy_(source.residual)
        graph.replay()
        self.last_clock=self.denoise_clocks.get(key)
        return output

    def denoise_timing(self):
        begin,end=self.last_clock
        return dict(gpu_denoise_ms=begin.elapsed_time(end))

    def prefix_timing(self):
        if self.prefix_timer=="timer":
            begin,end=self.last_prefix_clock.cpu().tolist()
            return dict(gpu_prefix_ms=(end-begin)/1.e6)
        begin,end=self.last_prefix_clock
        return dict(gpu_prefix_ms=begin.elapsed_time(end))

    def record_prefix(self,index):
        clock=self.capture_prefix_clock
        if clock is None:
            return
        if self.prefix_timer=="timer":
            self.routing.stamp_prefix(clock,index)
        else:
            clock[index].record()

    def device_routed(self,key,values,names,plan,outer):
        from qg128_port_graph import RoutedCapture,copy_tensors,allocate

        if any(route!="compute" for route in plan):
            raise ValueError("This routed comparison requires full denoising")
        if key not in self.entries:
            started=time.perf_counter()
            stream=torch.cuda.Stream()
            stream.wait_stream(outer)
            with torch.cuda.stream(stream):
                static=tuple(v.clone() for v in values)
                def run():
                    return self.compute(names,static[:-2],static[-2],static[-1],plan,{},())[0]
                for bit in (2,4,6,8,None):
                    self.port.active_width=bit
                    run()
                self.port.active_width=None
            stream.synchronize()
            timed,audited=(RoutedCapture(self.port,stream,audit=x) for x in (False,True))
            if self.measure_prefix:
                self.prefix_clocks[key]=(torch.empty(2,device="cuda",dtype=torch.int64) if self.prefix_timer=="timer"
                                         else tuple(torch.cuda.Event(enable_timing=True,external=True) for _ in range(2)))
            output=None
            try:
                for graph in (timed,audited):
                    self.routing=graph
                    self.capture_prefix_clock=self.prefix_clocks.get(key) if graph is timed else None
                    def execute():
                        nonlocal output
                        raw=run()
                        if output is None:
                            output=allocate(raw)
                        copy_tensors(output,raw)
                    graph.capture(execute)
            finally:
                self.routing=None
                self.capture_prefix_clock=None
            if len(timed.labels)!=93 or timed.labels!=audited.labels:
                raise ValueError(("Incomplete runtime precision graph",timed.labels))
            outer.wait_stream(stream)
            self.entries[key]=(timed,static,output)
            audited.replay()
            proof=audited.check()
            self.audit_graphs.append(audited)
            self.audit_by_key[key]=audited
            self.graph_stats["captures"]+=1
            self.graph_stats["replays"]+=1
            self.capture_times.append(dict(router=proof,capture_preparation_s=time.perf_counter()-started))
            return output,{}
        graph,static,out=self.entries[key]
        for dst,src in zip(static,values,strict=True):
            dst.copy_(src)
        (self.audit_by_key[key] if self.use_audit else graph).replay()
        self.last_prefix_clock=self.prefix_clocks.get(key)
        self.graph_stats["replays"]+=1
        return out,{}

    def query(self, request, rep, controller, observed_noise=None):
        meta, image, _, _, source_noise = request
        plan, sources, distances = controller.plan(request, rep)
        retain = tuple(step for step, route in enumerate(plan)
                       if controller.enabled and step < CHUNK_STEPS and route == "compute")
        names, pixels, tokens = self.prepare(image, meta["instruction"])
        noise = source_noise.to(tokens.device)
        if observed_noise is not None:
            actual = noise.detach().cpu().numpy()
            assert np.array_equal(actual, source_noise.numpy())
            observed_noise.update(actual_noise_sha256=digest(actual), noise_shape=list(actual.shape),
                                  noise_dtype=str(noise.dtype), token_ids_sha256=digest(tokens.cpu().numpy()),
                                  pixel_input_shapes=[list(x.shape) for x in pixels])
        before = self.graph_stats["replays"]
        actions, residuals = self.device(names, pixels, tokens, noise, plan, sources, retain)
        if actions.shape != (1, 16, 7) or tuple(residuals) != retain:
            raise ValueError((actions.shape, tuple(residuals), retain))
        controller.publish(request, rep, residuals)
        raw = actions[0].float().cpu().numpy()
        normal = raw.clip(-1, 1)
        normal[:, 6] = np.where(normal[:, 6] < .5, 0, 1)
        stats = self.core.get_action_stats(UNNORM)
        low, high = (np.asarray(stats[k]) for k in ("q01", "q99"))
        decoded = np.where(stats.get("mask", np.ones_like(low, dtype=bool)), .5 * (normal + 1) * (high - low) + low,
                           normal)
        events = []
        for step, route in enumerate(plan):
            event = dict(step=step, bits=self.depths[step], route=route,
                         executed_blocks=len(self.net.blocks) if route == "compute" else 0)
            if route == "step":
                event.update(source_step=step - 1, source_query=meta["query"], source_sequence=meta["sequence"],
                             source_rep=rep, source_bits=self.depths[step - 1])
            elif route == "chunk":
                source = sources[step]
                event.update(source_step=source.step, source_query=source.query, source_sequence=source.sequence,
                             source_rep=source.rep, source_bits=source.bits)
            events.append(event)
        return decoded, dict(routes=list(plan), bits=list(self.depths), events=events,
                             graph_replays=self.graph_stats["replays"] - before, chunk_distance=distances,
                             step_hits=plan.count("step"), chunk_hits=plan.count("chunk"),
                             output_sha256=digest(decoded), raw_normalized_gripper=raw[:, 6].tolist())


def install_a16(core, state, native_port=None):
    bench_file = WEST / "cogact/bench.py"
    spec = spec_from_file_location("west_cogact_bench", bench_file)
    bench = module_from_spec(spec)
    spec.loader.exec_module(bench)
    if bench.STEPS != STEPS:
        raise ValueError("Original CogACT A16 width schedule changed")
    if native_port is None:
        installed = bench.install(core, "paddedmix", state)
    else:
        from unittest.mock import patch
        from flash_rt.core.padded_fragment_slice import PaddedFragmentSliceLinear
        from qg128_native_port import supported

        original = PaddedFragmentSliceLinear.from_packed_planes
        entries = iter(json.loads((WEST / "cogact/banks.json").read_bytes()))

        def select(words,scale,zero,k,bias,*,model,rows):
            entry=next(entries)
            n=words.shape[-1]
            if (k,n,bias is not None)!=(entry["K"],entry["M"],entry["has_bias"]):
                raise ValueError("Install order disagrees with the West projection manifest")
            if not supported(k,n):
                return original(words,scale,zero,k,bias,model=model,rows=rows)
            members=entry["members"]
            if native_port.hybrid_action and members[0].startswith("action_model.net.blocks."):
                return original(words,scale,zero,k,bias,model=model,rows=rows)
            if (native_port.prefix_dispatch=="low-a16" and members[0].startswith("vlm.llm_backbone.llm.model.layers.")
                    and max(entry["depths"])<=4):
                return original(words,scale,zero,k,bias,model=model,rows=rows)
            if native_port.prefix_dispatch=="vision-a16" and members[0].startswith("vlm.vision_backbone."):
                return original(words,scale,zero,k,bias,model=model,rows=rows)
            paired_gate=(len(members)==2 and any("gate_proj" in name for name in members)
                         and any("up_proj" in name for name in members))
            return native_port.make("+".join(members),words,scale,zero,k,bias,entry["depths"],
                                    skinny=members[0].startswith("action_model."),bands=paired_gate)

        with patch.object(PaddedFragmentSliceLinear,"from_packed_planes",side_effect=select):
            installed = bench.install(core, "paddedmix", state)
        if next(entries,None) is not None:
            raise ValueError("Some archived projection banks were skipped")
        native_port.freeze()
    if not installed:
        raise ValueError("West A16 did not install its projection banks")
    return installed


def verify_rows(rows, enabled, requests):
    by_request = {(row["rep"], requests[row["index"]][0]["sequence"],
                   requests[row["index"]][0]["query"]): row for row in rows}
    for row in rows:
        meta = requests[row["index"]][0]
        assert row["graph_replays"] == 1 and row["bits"] == list(STEPS) and len(row["events"]) == len(STEPS)
        assert len([e for e in row["events"] if e["route"] == "compute"]) == len(STEPS) - row["step_hits"] - row["chunk_hits"]
        for e in row["events"]:
            if e["route"] == "compute":
                assert e["executed_blocks"] == 12
                continue
            assert enabled and e["executed_blocks"] == 0 and e["source_rep"] == row["rep"]
            assert e["source_sequence"] == meta["sequence"] and e["source_bits"] == e["bits"]
            if e["route"] == "step":
                assert e["source_query"] == meta["query"] and e["source_step"] == e["step"] - 1
            else:
                assert e["route"] == "chunk" and not meta["sequence_start"]
                assert e["source_query"] == meta["query"] - 1 and e["source_step"] == e["step"]
            source = by_request[(e["source_rep"], e["source_sequence"], e["source_query"])]
            source_event = source["events"][e["source_step"]]
            assert source_event["route"] == "compute" and source_event["bits"] == e["bits"]


def run_arm(engine, requests, arm, parent, setup, pipeline_path):
    out = parent / arm
    enabled = arm == "D1"
    out.mkdir(exist_ok=False)
    controller = ReuseController(enabled, engine.depths)
    start = time.perf_counter()
    captures_before = engine.graph_stats["captures"]
    prep_before = len(engine.capture_times)
    proof = []
    for request in requests:
        receipt = {}
        _, _ = engine.query(request, -1, controller, receipt)
        assert receipt["actual_noise_sha256"] == request[0]["noise_sha256"]
        proof.append(dict(index=request[0]["index"], **receipt))
    torch.cuda.synchronize()
    warmup_s = time.perf_counter() - start
    if engine.repeat_probe:
        for _ in range(2):
            engine.query(requests[0],-5,controller)
        watched={}
        for index in (0,0,0,7,0):
            request=requests[index]
            names,pixels,tokens=engine.prepare(request[1],request[0]["instruction"])
            action,_=engine.query(request,-5,controller)
            if not watched:
                watched={name:[] for name in ("action","index","pixels","tokens",*engine.probe_values)}
            watched["index"].append(index)
            watched["action"].append(action)
            watched["tokens"].append(digest(tokens.cpu().numpy()))
            watched["pixels"].append([digest(x.cpu().view(torch.uint8).numpy()) for x in pixels])
            for label,tensor in engine.probe_values.items():
                watched[label].append(tensor.float().cpu().numpy().copy())
        np.savez_compressed(out/"repeat-probe.npz",**{k:np.asarray(v) for k,v in watched.items()})
    if engine.port is not None and engine.port.routed and os.environ.get("QG128_PORT_CALIBRATE")=="1":
        from qg128_port_calibration import calibration

        engine.use_audit=True
        try:
            routing_calibration=calibration("cogact",Path(os.environ["QG128_PORT"]),requests,
                                            lambda:([g[0] for g in engine.entries.values()],engine.audit_graphs),
                                            lambda item:engine.query(item,-3,controller)[0])
            write(out/"router-calibration.json",routing_calibration)
        finally:
            engine.use_audit=False
    measured_start = dict(captures=engine.graph_stats["captures"], replays=engine.graph_stats["replays"])
    after=engine.denoise_timing if engine.measure_denoise else None
    if engine.measure_prefix:
        if engine.port is None or not engine.port.routed or after is not None:
            raise ValueError("Prefix events require routed capture with a single timing diagnostic")
        after=engine.prefix_timing
    rows, stats = measure(out, requests, 3, lambda request, rep: engine.query(request, rep, controller), graph=True,after=after)
    verify_rows(rows, enabled, requests)
    expected_replays = engine.graph_stats["replays"] - measured_start["replays"]
    if engine.graph_stats["captures"] != measured_start["captures"] or expected_replays != len(rows):
        raise RuntimeError("Updated route geometry caused a timed Graph capture or replay mismatch")
    step, chunk = (sum(row[k] for row in rows) for k in ("step_hits", "chunk_hits"))
    if (step > 0, chunk > 0) != (enabled, enabled):
        raise ValueError(f"Unexpected {arm} physical reuse counts: {step}, {chunk}")
    prep = engine.capture_times[prep_before:]
    captures = measured_start["captures"] - captures_before

    def replay():
        for request in requests[:2]:
            engine.query(request, -2, controller)

    graph_trace = trace_replay(out, replay)
    if engine.port is not None and engine.port.routed:
        for captured,_,_ in engine.entries.values():
            captured.check_replays()
    launches_per_query=1+len(engine.port.cogact_partitions) if engine.port is not None and engine.port.routed else 1
    if graph_trace["cuda_graph_launches"] != 2*launches_per_query:
        raise RuntimeError("Unexpected number of FlashRT Graph launches for the profiler queries")
    depth_plan = dict(bits=list(engine.depths), time_table=engine.time_proof)
    config = dict(**protocol(engine.core), **depth_plan, reuse_enabled=enabled, stage="whole_device_query",
                  frontend="West FlashRT CogACTPipeline", frontend_source=str(pipeline_path),
                  frontend_source_sha256=PIPELINE_SHA,
                  installation_sha256=sha(parent / "installation.json"), stages_sha256=sha(parent / "stages.json"),
                  scheduler_observation_threshold=OBSERVATION_LIMIT, scheduler_state_threshold=STATE_LIMIT,
                  scheduler_first_query_reset=True, scheduler_chunk_source_max_step=CHUNK_STEPS - 1,
                  scheduler_state_is_neural_input=False)
    write(out / "actual-config.json", config)
    write(out / "noise-proof.json", proof)
    write(out / "graph-proof.json", dict(**graph_trace, measured_replays=expected_replays,
                                         untimed_captures=captures, capture_preparation=prep))
    if engine.port is not None and engine.port.denoise_mode:
        write(out/"denoise-optimization.json",engine.port.denoise_receipt())
    write(out / "status.json", dict(status="PASS", arm=arm, actual_mode=(
        "West CogACT SBQ / QG128 NVFP4 and FP8" if arm.startswith("QG128-") else "West CogACT SBQ / original A16"),
                                    **setup, total_untimed_preparation_s=warmup_s,
                                    graph_captures=captures, graph_replays=expected_replays,
                                    step_hits=step, chunk_hits=chunk, **stats))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    expected_pipeline = WEST / "runtime/FlashRT/flash_rt/models/cogact/pipeline.py"
    import inspect
    pipeline_path = Path(inspect.getfile(CogACTPipeline))
    assert pipeline_path.resolve() == expected_pipeline.resolve() and sha(pipeline_path) == PIPELINE_SHA
    assert sha(args.inputs) == FROZEN_INPUT_SHA
    requests = load_requests(args.inputs)
    write(args.out / "inputs-read.json", dict(file=str(args.inputs), sha256=sha(args.inputs),
                                              rows=[request[0] for request in requests]))
    assert torch.cuda.get_device_name() == "NVIDIA GeForce RTX 5090"
    torch.set_num_threads(4)
    torch.manual_seed(8721)
    start = time.perf_counter()
    core = load_policy()
    torch.cuda.synchronize()
    load_s = time.perf_counter() - start
    print(f"Loaded CogACT in {load_s:.1f}s", flush=True)
    start = time.perf_counter()
    state = SimpleNamespace(current=-1)
    native_port = None
    if os.environ.get("QG128_PORT_MODE") in ("native","full"):
        from qg128_native_port import NativePort
        native_port = NativePort()
    packed = install_a16(core, state,native_port)
    if os.environ.get("QG128_COGACT_AUDIT_VECTOR")=="1":
        from check_qg128_vector import verify_banks

        root=Path(os.environ["QG128_PORT"])
        checks=verify_banks(((name,bank) for name,(bank,_) in native_port.sites.items()),
                           root/"build/libpi05_qg128_stream.so")
        write(args.out/"real-vector-packets.json",checks)
        if any(row["weight_mismatches"] or row["scale_mismatches"] for row in checks):
            raise ValueError("Real QG128 vector packets differ from the archived transcode")
    stages = install_policy_stages(core, "cogact")
    torch.cuda.synchronize()
    setup_s = time.perf_counter() - start
    print(f"Installed {len(packed)} West projection banks in {setup_s:.1f}s", flush=True)
    write(args.out / "installation.json", dict(backend="West paddedmix" if native_port is None else "West with QG128 native projection port", banks=packed,
                                                native_port=[] if native_port is None else native_port.layers,
                                                bank_source_sha256=sha(WEST / "cogact/banks.json"),
                                                routing_source_sha256=sha(WEST / "cogact/frozen.json"),
                                                old_bench_sha256=sha(WEST / "cogact/bench.py")))
    write(args.out / "stages.json", stages)
    start = time.perf_counter()
    engine = PairedCogACTPipeline(core,state,native_port)
    torch.cuda.synchronize()
    if os.environ.get("QG128_DENOISE_FIXED_PREFIX")=="1":
        from qg128_denoise_actions import check_fixed_prefix
        check_fixed_prefix(engine,requests,Path(os.environ["QG128_PORT"]),args.out)
        return
    setup = dict(checkpoint_load_s=load_s, quantization_and_stage_setup_s=setup_s,
                 timestep_precompute_s=time.perf_counter() - start)
    arms = (("QG128-full" if native_port.fused and native_port.routed else "QG128-fused" if native_port.fused
             else "QG128-routed" if native_port.routed else "QG128-native"),) if native_port is not None else (
        ("D2",) if os.environ.get("QG128_PORT_MODE")=="d2" else ("D2","D1"))
    if os.environ.get("QG128_COGACT_MATCHED_STATIC")=="1":
        if arms!=("QG128-full",) or not native_port.fp8_trials:
            raise ValueError("Matched static continuation requires the tuned CogACT route")
        arms+=("QG128-fused",)
        setup["shared_fp8_algorithm_cache"]=True
        if os.environ.get("QG128_COGACT_TEST_PARTITIONS")=="1":
            arms=("QG128-full","QG128-split","QG128-fused")
    for arm in arms:
        if setup.get("shared_fp8_algorithm_cache") and arm!="QG128-full":
            torch.cuda.synchronize()
            engine.entries.clear()
            engine.audit_by_key.clear()
            engine.audit_graphs.clear()
            native_port.routed=arm=="QG128-split"
            native_port.cogact_partitions=(24,51,83) if native_port.routed else ()
        run_arm(engine, requests, arm, args.out, setup, pipeline_path)
        print(f"{arm} validated", flush=True)
    if arms == ("D2","D1"):
        config_d1, config_d2 = [json.loads((args.out / arm / "actual-config.json").read_bytes()) for arm in ("D1", "D2")]
        assert config_d1.pop("reuse_enabled") is True and config_d2.pop("reuse_enabled") is False and config_d1 == config_d2
    write(args.out / "status.json", dict(status="PASS", arms=arms,
                                         graph_executor="flash_rt.core.cuda_graph.CUDAGraph.replay"))


if __name__ == "__main__":
    main()
