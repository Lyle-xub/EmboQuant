"""Run West's whole-query CogACT FlashRT frontend on the frozen LIBERO requests."""

import argparse
from collections import Counter
from contextlib import ExitStack,nullcontext
import csv
from dataclasses import dataclass
from importlib.util import module_from_spec, spec_from_file_location
import gzip
import json
import os
import re
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch

from cogact import (CODE, UNNORM, digest, load_policy, load_requests, measure,
                    protocol, sha, write)
from flash_rt.core.interop_graph import StageGraph
from flash_rt.models.cogact.pipeline import CogACTPipeline
from flash_rt.models.cogact.slice_dit import install_policy_stages


WEST = CODE / "experiments/current/west-a16-matched-side-20261128"
PIPELINE_SHA = "44a2c93ca5193b4357a20abda4f2bb290438763c24e0b53d814c26b4aaffe732"
FROZEN_INPUT_SHA = "cf339eb3536d32fccc42bea3ac484b0f5c2f3edb571cb13167f053e3a9ef9c5f"
ROUTER_CALIBRATION_SHA = "cf59f99b62c0ab47d91b2178901565cfe7d344f869ddf64e799951d617830afe"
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

        if meta["sequence_start"]:
            self.last_request = None
            self.bank.clear()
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
        self.last_route_labels=()
        self.last_router=None
        self.cuts_by_label=None
        if self.port is not None and self.port.routed:
            path=Path(os.environ.get("QMQ_COGACT_ROUTER_CALIBRATION", Path(__file__).with_name("router-calibration-exact-v8.json")))
            if sha(path)!=ROUTER_CALIBRATION_SHA:
                raise ValueError("CogACT exact-v8 calibration changed")
            frozen=json.loads(path.read_bytes())
            self.cuts_by_label=dict(zip(frozen["graph_labels"][0],frozen["cuts"][0],strict=True))
            if len(self.cuts_by_label)!=93:
                raise ValueError("Incomplete CogACT exact-v8 calibration")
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
                residual=previous
                h=self.reuse_or_compute(step,h,bits,residual)
                previous = None
            elif route == "chunk":
                h=self.reuse_or_compute(step,h,bits,chunk_in[step])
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

    def reuse_or_compute(self,step,h,bits,residual):
        if self.routing is None:
            return h+residual

        def execute():
            if self.port.active_width is None:
                return h+residual
            return self.blocks(h)

        return self.routing.split(f"denoise.{step}",h,bits,execute)

    def device(self, names, pixels, tokens, noise, plan, sources, retain):
        if noise.shape != (1, 16, 7) or noise.dtype != torch.float32:
            raise ValueError("SBQ requires the full frozen 16×7 FP32 initial noise")
        values = (*pixels, tokens, noise)
        outer = torch.cuda.current_stream()
        shapes = tuple((tuple(value.shape), value.dtype, value.device) for value in values)
        key = (names, shapes, plan, retain, outer.cuda_stream)
        if self.port is not None and self.port.routed:
            return self.device_routed(key,values,names,plan,sources,retain,outer)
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

    def device_routed(self,key,values,names,plan,sources,retain,outer):
        from qg128_port_graph import RoutedCapture,copy_tensors,allocate

        expected=tuple(self.cuts_by_label)
        reused=tuple(step for step,route in enumerate(plan) if route=="chunk")
        if reused!=tuple(sources):
            raise ValueError("Cross-query graph inputs disagree with the current request plan")
        if key not in self.entries:
            started=time.perf_counter()
            stream=torch.cuda.Stream()
            stream.wait_stream(outer)
            with torch.cuda.stream(stream):
                static=tuple(v.clone() for v in values)
                incoming={step:source.residual.clone() for step,source in sources.items()}
                def run():
                    actions,residuals=self.compute(names,static[:-2],static[-2],static[-1],plan,incoming,retain)
                    return actions,tuple(residuals[step] for step in retain)
                try:
                    for bit in (2,4,6,8,None):
                        self.port.active_width=bit
                        run()
                finally:
                    self.port.active_width=None
            stream.synchronize()
            timed,audited=(RoutedCapture(self.port,stream,audit=x) for x in (False,True))
            if self.measure_prefix:
                self.prefix_clocks[key]=(torch.empty(2,device="cuda",dtype=torch.int64) if self.prefix_timer=="timer"
                                         else tuple(torch.cuda.Event(enable_timing=True,external=True) for _ in range(2)))
            output=None
            captured_calls=[]
            try:
                for graph in (timed,audited):
                    self.routing=graph
                    self.capture_prefix_clock=self.prefix_clocks.get(key) if graph is timed else None
                    block_calls=[]
                    self.fused_capture_blocks=block_calls
                    def execute():
                        nonlocal output
                        raw=run()
                        if output is None:
                            output=allocate(raw)
                        copy_tensors(output,raw)
                    graph.capture(execute)
                    captured_calls.append(block_calls)
                    graph.calibrate([self.cuts_by_label[label] for label in graph.labels])
            finally:
                self.routing=None
                self.capture_prefix_clock=None
                self.fused_capture_blocks=None
            if tuple(timed.labels)!=expected or timed.labels!=audited.labels:
                raise ValueError(("Incomplete runtime precision graph",timed.labels))
            expected_blocks=[(step if bit==self.depths[step] else STEPS.index(bit),block)
                             for step,route in enumerate(plan)
                             for bit in (2,4,6,8) if route=="compute" or bit!=self.depths[step]
                             for block in range(len(self.net.blocks))]
            if any(blocks!=expected_blocks for blocks in captured_calls):
                raise ValueError(("Incorrect precision branch capture coverage",plan,captured_calls))
            outer.wait_stream(stream)
            self.entries[key]=(timed,static,output,incoming)
            self.audit_graphs.append(audited)
            self.audit_by_key[key]=audited
            self.graph_stats["captures"]+=1
            self.capture_times.append(dict(captured_plan=list(plan),retained_steps=list(retain),
                computed_steps=[step for step,route in enumerate(plan) if route=="compute"],
                full_compute_widths_per_compute=4, full_compute_widths_per_reuse=3,
                captured_block_calls=captured_calls[0],
                router_slots=list(expected),timed_graph_nodes=timed.nodes,audit_graph_nodes=audited.nodes,
                capture_preparation_s=time.perf_counter()-started))
        graph,static,out,incoming=self.entries[key]
        for dst,src in zip(static,values,strict=True):
            dst.copy_(src)
        for step,source in sources.items():
            incoming[step].copy_(source.residual)
        self.last_router=self.audit_by_key[key] if self.use_audit else graph
        self.last_router.replay()
        self.last_route_labels=expected
        self.last_prefix_clock=self.prefix_clocks.get(key)
        self.graph_stats["replays"]+=1
        actions,residuals=out
        return actions,dict(zip(retain,residuals,strict=True))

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
                             computed_steps=[i for i,route in enumerate(plan) if route=="compute"],
                             action_slots=list(range(decoded.shape[0])),output_shape=list(decoded.shape),
                             internal_action_shape=list(actions.shape),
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
        if native_port.prefix_dispatch!="native":
            raise ValueError("The shared-cache comparison requires the anchor's native prefix dispatch")
        native_port.shared_padded_widths={}
        native_port.shared_padded_receipts={}

        def padded_branches(bank,members,preferred):
            # Keep the archived preferred tail and a W6 sibling in one bank.
            def bind(bits,*,prepared=True):
                if bits!=preferred:
                    raise ValueError(f"Incorrect original padded tail binding: {members}")
                bank.prepare((preferred,6))
                def project(x):
                    actual=6 if native_port.active_width==6 else preferred
                    native_port.shared_padded_widths[members].add(actual)
                    rows=x.numel()//bank.in_features
                    receipts=native_port.shared_padded_receipts[members]
                    if (actual,rows) not in receipts:
                        record=bank.describe(rows,actual)
                        if record["compiled_weight_width"]!=actual:
                            raise ValueError(("Wrong physical padded tail CUBIN width", members,actual,record))
                        receipts[actual,rows]={k:record[k] for k in ("cubin_sha256","executable_sha256","mangled_name","physical_k","physical_n")}
                    return bank(x,bits=actual)
                return project
            native_port.shared_padded_widths[members]=set()
            native_port.shared_padded_receipts[members]={}
            bank.bind=bind

        def select(words,scale,zero,k,bias,*,model,rows):
            entry=next(entries)
            n=words.shape[-1]
            if (k,n,bias is not None)!=(entry["K"],entry["M"],entry["has_bias"]):
                raise ValueError("Install order disagrees with the West projection manifest")
            if not supported(k,n):
                bank=original(words,scale,zero,k,bias,model=model,rows=rows)
                members=tuple(entry["members"])
                if entry["depths"] in ([2],[4]) and all(name.startswith("vlm.") for name in members):
                    if type(bank).__name__!="PaddedFragmentSliceLinear":
                        raise ValueError(("Expected padded SigLIP tail", members))
                    padded_branches(bank,members,entry["depths"][0])
                return bank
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


def kernel_receipt(events,rows):
    signatures=Counter()
    score_count=0
    norm_count=0
    for event in events:
        if event.get("cat")!="kernel":
            continue
        name=event["name"]
        if "route_default_or_alternate" in name:
            score_count+=1
        if "qg128_cogact_residual_layernorm" in name:
            norm_count+=1
        if "e4m3" in name and "cublas" in name and "gemm" in name:
            args=event["args"]
            signatures[(name,tuple(args.get("grid",[])),tuple(args.get("block",[])))]+=1
    blocks=sum(e["executed_blocks"] for row in rows for e in row["events"])
    # A computed DiT step performs one post-attention fused LayerNorm per
    # block and one post-MLP fused LayerNorm for every block except the last.
    expected_norm=2*blocks-sum(len(row["computed_steps"]) for row in rows)
    if score_count!=93*len(rows) or norm_count!=expected_norm or not signatures:
        raise ValueError(("Routed GPU trace differs from physical plan",score_count,norm_count,expected_norm))
    return dict(gpu_scorer_calls=score_count,gpu_dit_residual_layernorm_calls=norm_count,
                expected_gpu_dit_residual_layernorm_calls=expected_norm,
                fp8_gemm=[dict(kernel=name,grid=grid,block=block,calls=calls)
                          for (name,grid,block),calls in sorted(signatures.items())])


def profile_pair(engine,requests,arms,out,receipts):
    # One CUPTI session covers both arms. Restarting Kineto in the same
    # process after a conditional-graph collection caused a CUDA fault.
    activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(activities=activities) as profiler:
        for arm in reversed(arms):
            controller=ReuseController(arm=="D1",engine.depths)
            with torch.profiler.record_function("CogACT timed graph "+arm):
                for request,row in zip(requests,receipts[arm]["rows"],strict=True):
                    action,evidence=engine.query(request,-2,controller)
                    assert evidence["routes"]==row["routes"] and action.shape==(16,7) and np.isfinite(action).all()
                torch.cuda.synchronize()
    raw=out/"graph-trace-paired.json.gz"
    profiler.export_chrome_trace(str(raw))
    with gzip.open(raw,"rt") as stream:
        data=json.load(stream)
    events=data["traceEvents"]
    for arm in arms:
        marker,=[e for e in events if e.get("name")=="CogACT timed graph "+arm and
                 e.get("ph")=="X" and e.get("cat")=="user_annotation"]
        begin,end=marker["ts"],marker["ts"]+marker["dur"]
        arm_events=[e for e in events if e.get("ph")=="M" or begin<=e.get("ts",0)<=end]
        launches=[e["name"] for e in arm_events if "cudagraphlaunch" in e.get("name","").casefold()]
        kernels=[e["name"] for e in arm_events if e.get("cat")=="kernel"]
        if len(launches)!=len(requests) or not kernels:
            raise RuntimeError(f"Unexpected number of CogACT CUDA Graph launches in {arm}: {len(launches)}")
        with gzip.open(out/arm/"graph-trace.json.gz","wt") as stream:
            json.dump({**data,"traceEvents":arm_events},stream)
        receipt=receipts[arm]
        write(out/arm/"graph-proof.json",dict(cuda_events=len(kernels),cuda_graph_launches=len(launches),
            graph_launch_names=sorted(set(launches)),kernel_names=sorted(set(kernels)),
            **kernel_receipt(arm_events,receipt["rows"]),measured_replays=receipt["replays"],
            untimed_captures=receipt["captures"],capture_preparation=receipt["prep"],
            full_paired_trace=raw.name))
        write(out/arm/"status.json",receipt["status"])
    for captured,*_ in engine.entries.values():
        captured.check_replays()


def audit_requests(engine, requests, rows, out, enabled):
    expected=[row for row in rows if row["rep"]==0]
    engine.use_audit=True
    controller=ReuseController(enabled,engine.depths)
    locked=[]
    audited_actions={}
    try:
        with np.load(out/"actions.npz") as timed:
            for request,row in zip(requests,expected,strict=True):
                action,event=engine.query(request,0,controller)
                proof=engine.last_router.check()
                if (event["events"]!=row["events"] or event["graph_replays"]!=1 or
                        len(proof["selected"])!=93 or action.shape!=(16,7) or not np.isfinite(action).all()):
                    raise ValueError("Audited GPU routing or output geometry disagrees with the timed result")
                key=row["action"]
                audited_actions[key]=action
                locked.append(dict(index=row["index"],route_receipts=event["events"],
                    selected_widths=proof["selected"],feature_rms=proof["feature_rms"],graph_replays=1,
                    output_sha256=event["output_sha256"],timed_output_sha256=row["output_sha256"],
                    audit_vs_timed=action_error(action-timed[key])))
        np.savez_compressed(out/"audit-actions.npz",**audited_actions)
        labels=list(engine.last_route_labels)
        write(out/"router-replay-audit.json",dict(labels=labels,requests=locked,
              calibration_sha256=ROUTER_CALIBRATION_SHA,locked=True,
              reused_step_branch="same-width residual addition; other widths capture a full DiT stack"))
        if not enabled:
            supplemental=[]
            for graph in engine.audit_graphs:
                graph.pin(False)
            try:
                for request in requests:
                    action,event=engine.query(request,-3,controller)
                    proof=engine.last_router.check(locked=False)
                    assert np.isfinite(action).all() and action.shape==(16,7)
                    supplemental.append(dict(index=request[0]["index"],widths=proof["selected"],
                                             action_sha256=event["output_sha256"],actions=action.tolist()))
                if set(bit for row in supplemental for bit in row["widths"])!=set(STEPS):
                    raise ValueError("The supplemental GPU replays did not exercise all four widths")
                write(out/"four-width-supplement.json",dict(labels=labels,requests=supplemental,locked=False))
            finally:
                for graph in engine.audit_graphs:
                    graph.pin(True)
    finally:
        engine.use_audit=False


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
    if not enabled:
        if not engine.port.fp8_shapes:
            raise ValueError("No native FP8 GEMM algorithms were selected during D2 preparation")
        engine.port.fp8_frozen=True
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

    audit_requests(engine,requests,rows,out,enabled)

    depth_plan = dict(bits=list(engine.depths), time_table=engine.time_proof)
    config = dict(**protocol(engine.core), **depth_plan, reuse_enabled=enabled, stage="whole_device_query",
                  frontend="West FlashRT CogACTPipeline", frontend_source=str(pipeline_path),
                  frontend_source_sha256=PIPELINE_SHA,
                  installation_sha256=sha(parent / "installation.json"), stages_sha256=sha(parent / "stages.json"),
                  scheduler_observation_threshold=OBSERVATION_LIMIT, scheduler_state_threshold=STATE_LIMIT,
                  scheduler_first_query_reset=True, scheduler_chunk_source_max_step=CHUNK_STEPS - 1,
                  scheduler_state_is_neural_input=False,router_calibration_sha256=ROUTER_CALIBRATION_SHA,
                  router_slots=93,router_widths_locked=True,fp8_algorithms_frozen=True,
                  fp8_tuned_shapes=sorted(engine.port.fp8_shapes),
                  fp8_cache="same NativePort GemmRunner instance and cached algorithms; no post-D2-warmup tuning")
    write(out / "actual-config.json", config)
    write(out / "noise-proof.json", proof)
    if engine.port is not None and engine.port.denoise_mode:
        write(out/"denoise-optimization.json",engine.port.denoise_receipt())
    status=dict(status="PASS",arm=arm,actual_mode="West CogACT SBQ / QG128 NVFP4 and FP8 live CUDA router",
                **setup,total_untimed_preparation_s=warmup_s,graph_captures=captures,
                graph_replays=expected_replays, step_hits=step,chunk_hits=chunk,**stats)
    write(out/"timing-status.json",{**status,"status":"TIMED_AND_AUDITED"})
    return dict(rows=rows[:len(requests)],replays=expected_replays,captures=captures,prep=prep,status=status)


def action_error(delta):
    return dict(motion_max_abs=float(np.abs(delta[...,:6]).max()),
                motion_mae=float(np.abs(delta[...,:6]).mean()),
                mae=float(np.abs(delta).mean()),rmse=float(np.sqrt(np.square(delta).mean())),
                gripper_slots_changed=int(np.count_nonzero(delta[...,6])))


def interleaved_pair(engine,requests,receipts,out):
    arms=("D1","D2")
    controllers={arm:ReuseController(arm=="D1",engine.depths) for arm in arms}
    before=engine.graph_stats.copy()
    rows=[]
    outputs={}
    count=8
    for rep in range(count):
        for i,request in enumerate(requests):
            order=arms if (rep+i)%2==0 else arms[::-1]
            for position,arm in enumerate(order):
                torch.cuda.synchronize()
                start=time.perf_counter_ns()
                action,receipt=engine.query(request,rep,controllers[arm])
                torch.cuda.synchronize()
                wall_ms=(time.perf_counter_ns()-start)/1.e6
                standard=receipts[arm]["rows"][i]
                assert receipt["events"]==standard["events"] or all(
                    {k:v for k,v in actual.items() if k!="source_rep"}==
                    {k:v for k,v in expected.items() if k!="source_rep"}
                    for actual,expected in zip(receipt["events"],standard["events"],strict=True))
                assert action.shape==(16,7) and np.isfinite(action).all() and receipt["graph_replays"]==1
                key=f"{arm}-r{rep}-q{i}"
                outputs[key]=action
                rows.append(dict(arm=arm,rep=rep,index=i,sequence=request[0]["sequence"],
                                 position=position,ms=wall_ms,action=key,**receipt))
    if (engine.graph_stats["captures"]!=before["captures"] or
            engine.graph_stats["replays"]-before["replays"]!=len(rows)):
        raise ValueError("Interleaved CogACT timed Graph capture or replay detected")
    for arm in arms:
        verify_rows([row for row in rows if row["arm"]==arm],arm=="D1",requests)
    target=out/"interleaved"
    target.mkdir()
    write(target/"samples.json",rows)
    csv_keys=("arm","rep","index","sequence","position","ms","step_hits","chunk_hits","graph_replays","action")
    with (target/"samples.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=csv_keys,extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(target/"actions.npz",**outputs)
    summary={}
    for arm in arms:
        branch=[r for r in rows if r["arm"]==arm]
        values=np.array([r["ms"] for r in branch])
        summary[arm]=dict(n=len(branch),p50_ms=float(np.median(values)),p95_ms=float(np.percentile(values,95)),
                          per_position_p50_ms=[float(np.median([x["ms"] for x in branch if x["position"]==p]))
                                                for p in (0,1)])
    pairs=[{r["arm"]:r for r in set_of_two} for set_of_two in zip(rows[::2],rows[1::2],strict=True)]
    deltas=np.array([p["D1"]["ms"]-p["D2"]["ms"] for p in pairs])
    errors=np.stack([outputs[p["D1"]["action"]]-outputs[p["D2"]["action"]] for p in pairs])
    write(target/"status.json",dict(status="PASS",design="alternating arm order within each paired request; isolated controllers",
              arms=summary,pairs=len(pairs),delta_d1_minus_d2_p50_ms=float(np.median(deltas)),
              delta_d1_minus_d2_p05_ms=float(np.percentile(deltas,5)),
              delta_d1_minus_d2_p95_ms=float(np.percentile(deltas,95)),action_error=action_error(errors)))


def verify_pair(out):
    d1,d2=(out/arm for arm in ("D1","D2"))
    configs=[json.loads((path/"actual-config.json").read_bytes()) for path in (d1,d2)]
    if [cfg.pop("reuse_enabled") for cfg in configs]!=[True,False] or configs[0]!=configs[1]:
        raise ValueError("CogACT reuse arms disagree on shared configuration")
    audit1,audit2=(json.loads((path/"router-replay-audit.json").read_bytes()) for path in (d1,d2))
    if audit1["labels"]!=audit2["labels"] or any(a["selected_widths"]!=b["selected_widths"]
            for a,b in zip(audit1["requests"],audit2["requests"],strict=True)):
        raise ValueError("Locked GPU precision differs between CogACT D1/D2")
    trace1,trace2=(json.loads((path/"graph-proof.json").read_bytes()) for path in (d1,d2))
    if trace1["fp8_gemm"]!=trace2["fp8_gemm"]:
        raise ValueError("Matched CogACT prefix changed FP8 GEMM kernel signature or call counts")
    anchor=Path(os.environ["QG128_COGACT_REFERENCE_ROOT"])
    with (np.load(d1/"actions.npz") as a,np.load(d2/"actions.npz") as b,
          np.load(anchor/"actions.npz") as historical):
        if a.files!=b.files:
            raise ValueError("CogACT paired action keys differ")
        delta=np.stack([a[key]-b[key] for key in a.files])
        per_query=[dict(action=key,**action_error(error)) for key,error in zip(a.files,delta,strict=True)]
        same_input={}
        for label,archive in (("D1",a),("D2",b),("exact_v8",historical)):
            repeats=np.stack([archive[key]-archive["r0"+key[2:]] for key in archive.files if not key.startswith("r0-")])
            same_input[label]=action_error(repeats)
        historical_error=action_error(np.stack([b[key]-historical[key] for key in b.files]))
    write(out/"paired-action-error.json",dict(per_query=per_query,shape=list(delta.shape),
        **action_error(delta),same_input_repeat_minus_first=same_input,D2_minus_exact_v8=historical_error,
        fp8_graph_signatures_exact_match=True,locked_precision_receipts_exact_match=True))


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
    if native_port is None or not native_port.routed or not native_port.action_chain or native_port.fp8_trials!=20:
        raise ValueError("The paired run requires the tuned CogACT exact-v8 route")
    arms=("D2","D1")
    setup["shared_fp8_algorithm_cache"]=True
    receipts={}
    for arm in arms:
        receipts[arm]=run_arm(engine,requests,arm,args.out,setup,pipeline_path)
        print(f"{arm} timed and audited",flush=True)
    interleaved_pair(engine,requests,receipts,args.out)
    print("Balanced interleaved pair timed",flush=True)
    profile_pair(engine,requests,arms,args.out,receipts)
    verify_pair(args.out)
    write(args.out / "status.json", dict(status="PASS", arms=arms,
                                         graph_executor="cudaGraphLaunch via ir_replay_children"))


if __name__ == "__main__":
    main()
