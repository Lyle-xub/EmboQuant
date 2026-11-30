"""Paired locked-route GR00T comparison on the exact-v8 pointer frontend."""

import argparse
from contextlib import nullcontext
from collections import Counter
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from groot_native import action_array, digest, file_digest, load_policy, profile, requests, save, save_status
from groot_upstream import AuxAdapter

WEST = Path(os.environ.get("VLA_GROOT_MATCHED_ROOT") or (
    Path(os.environ.get("VLA_CURRENT_ROOT", ".")) / "west-a16-matched-side-20261128"
))
WEST_SOURCE = WEST / "runtime/FlashRT"
PLAN_PATH = Path(os.environ.get("VLA_GROOT_PLAN") or WEST / "groot/groot-droid-plan.json")
CHECKPOINT = Path(os.environ.get("VLA_GROOT_CHECKPOINT", "checkpoints/groot-libero_10"))


def host_tensor(policy, observation):
    from gr00t.policy.gr00t_policy import MessageType, _rec_to_dtype

    policy.check_observation(observation)
    single = policy._unbatch_observation(observation)[0]
    step = policy._to_vla_step_data(single)
    item = policy.processor([{"type": MessageType.EPISODE_STEP.value, "content": step}])
    return _rec_to_dtype(policy.collate_fn([item]), dtype=torch.bfloat16)["inputs"]


def release_aux(policy, observation):
    prep = host_tensor(policy, observation)
    helper = AuxAdapter(policy)
    aux, state = helper(observation)
    aux["pixel_values"] = prep["pixel_values"]
    aux["interpolated_pos"] = helper.visual.fast_pos_embed_interpolate(aux["grid_thw"])
    aux["state_normalized"] = state
    aux = {key: value.detach().cpu().clone() for key, value in aux.items()}
    aux["metadata"] = {"instruction": observation["language"][policy.language_key][0][0]}
    if tuple(aux["grid_thw"].shape) != (2, 3) or tuple(aux["state_normalized"].shape) != (1, 1, 132):
        raise ValueError("Unexpected West-native SBQ calibration geometry")
    return aux


class Graphs:
    def __init__(self, pipeline):
        self.pipeline = pipeline
        self.graphs = {}
        self.captures = []
        self.replays = Counter()
        self.stream = torch.cuda.Stream()
        self.route_proofs=[]
        self.audit_by_label={}
        self.use_audit=False
        self.calibration_by_slot={}
        self.query_audits=[]
        self.live = False
        self.timing=bool(os.environ.get("QG128_DENOISE_MODE")) and os.environ.get("QG128_DENOISE_TIMING","1")=="1"
        self.denoise_events={}

    def call(self, label, func):
        port=getattr(self.pipeline,"native_port",None)
        if port is not None and (port.routed or port.group_control):
            return self.routed_call(label,func,port)
        if label not in self.graphs:
            # Record real pointer-frontend dispatch during capture. This record
            # belongs to setup and is never collected in a timed replay.
            action = self.pipeline.live_actions.clone()
            current = torch.cuda.current_stream()
            self.stream.wait_stream(current)
            prefetch=None
            if port is not None:
                port.weight_action=label[0]=="denoise"
            with torch.cuda.stream(self.stream):
                if port is not None and port.prefetch and (port.prefetch_scope=="all" or port.weight_action):
                    prefetch=port.discover_weights(func)
                else:
                    func()
                self.pipeline.live_actions.copy_(action)
            current.wait_stream(self.stream)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            trace = []
            self.pipeline.trace = trace
            start = time.perf_counter()
            if self.timing and label[0]=="denoise":
                self.denoise_events[label]=tuple(torch.cuda.Event(enable_timing=True,external=True) for _ in range(2))
            clock=self.denoise_events.get(label)
            try:
                with torch.cuda.graph(graph, stream=self.stream),(
                        prefetch.active() if prefetch else nullcontext()):
                    if clock:
                        clock[0].record()
                    func()
                    if clock:
                        clock[1].record()
            finally:
                self.pipeline.trace = None
            self.captures.append({"stage": list(label), "capture_s": time.perf_counter() - start,
                                  "projection_calls": [list(row) for row in trace]})
            self.graphs[label] = graph
        self.graphs[label].replay()
        self.replays[label] += 1

    def routed_call(self,label,func,port):
        from qg128_port_graph import RoutedCapture

        if label in self.graphs:
            graph=(self.audit_by_label if self.use_audit else self.graphs)[label]
            graph.replay()
            if self.use_audit:
                self.query_audits.append((label,graph))
            self.replays[label]+=1
            return
        pipeline=self.pipeline
        action=pipeline.live_actions.clone()
        outer=torch.cuda.current_stream()
        self.stream.wait_stream(outer)
        weight_plan=None
        with torch.cuda.stream(self.stream):
            for bits in ((2,4,6,8,None) if port.routed else (None,)):
                port.active_width=bits
                func()
                pipeline.live_actions.copy_(action)
            if port.prefetch:
                from qg128_port_prefetch import RoutedWeightPlan

                weight_plan=RoutedWeightPlan(port)
                pipeline.route_capture=weight_plan
                try:
                    weight_plan.record(func)
                finally:
                    pipeline.route_capture=None
                pipeline.live_actions.copy_(action)
        port.active_width=None
        self.stream.synchronize()
        started=time.perf_counter()
        timed=RoutedCapture(port,self.stream,weight_plan=weight_plan,conditional=port.routed)
        audited=RoutedCapture(port,self.stream,audit=True,weight_plan=weight_plan) if port.routed else None
        try:
            for graph in ((timed,audited) if audited is not None else (timed,)):
                pipeline.route_capture=graph
                graph.capture(func)
        finally:
            pipeline.route_capture=None
        expected=44 if label==("prefix",) else 1
        if len(timed.labels)!=expected or (audited is not None and timed.labels!=audited.labels):
            raise ValueError(f"Routed segment count differs in {label}")
        outer.wait_stream(self.stream)
        self.graphs[label]=timed
        if audited is not None:
            if self.calibration_by_slot:
                cuts=[self.calibration_by_slot[slot] for slot in timed.labels]
                timed.calibrate(cuts)
                audited.calibrate(cuts)
            if self.live:
                timed.pin(False)
                audited.pin(False)
            audited.replay()
            proof=audited.check(locked=not self.live)
            self.route_proofs.append(audited)
            self.audit_by_label[label]=audited
            self.captures.append(dict(stage=list(label),capture_s=time.perf_counter()-started,router=proof))
        else:
            timed.replay()
            self.captures.append(dict(stage=list(label),capture_s=time.perf_counter()-started,
                                      grouped_static_labels=timed.labels))
        self.replays[label]+=1

    def audited_slots(self):
        slots=[]
        for label,graph in self.query_audits:
            proof=graph.check()
            slots.extend(
                dict(slot=name, bits=bit, execution="residual_add" if len(label)>2 and label[2]!="compute"
                     else "model_compute")
                for name,bit in zip(proof["labels"],proof["selected"],strict=True)
            )
        if len(slots)!=48:
            raise ValueError(f"Expected 48 actual routed slots, saw {len(slots)}")
        return slots


def bank_factory(encodings, native_port=None):
    from flash_rt.core.fragment_slice import FragmentSliceLinear, catalog
    from planes import Planes

    entries = catalog(Path(os.environ["FLASHRT_FRAGMENT_CATALOG"]))[0]
    if native_port is not None:
        from qg128_native_port import supported

    def make(name, weights, widths):
        rep = Planes.encode(weights)
        key = ("groot", weights.shape[1], weights.shape[0])
        bias = (
            torch.zeros(weights.shape[0], device=weights.device, dtype=torch.bfloat16)
            if key + (False,) not in entries and key + (True,) in entries else None
        )
        use_port=native_port is not None and supported(weights.shape[1],weights.shape[0])
        if use_port and native_port.hybrid_action and name.startswith("action_head.model.transformer_blocks."):
            use_port=False
        if use_port:
            bank = native_port.make(name,rep.words,rep.scale,rep.zero,rep.k,bias,widths,
                                    skinny=name.startswith("action_head."))
        else:
            bank = FragmentSliceLinear.from_packed_planes(rep.words, rep.scale, rep.zero, rep.k, bias, model="groot")
        encodings.append({
            "name": name,
            "widths": widths,
            "K": weights.shape[1],
            "N": weights.shape[0],
            "backend": type(bank).__name__,
            "packed_planes_sha256": {
                key: digest(tensor.contiguous().view(torch.uint8).cpu().numpy())
                for key, tensor in (("words", rep.words), ("scale", rep.scale), ("zero", rep.zero))
            },
        })
        alternate=bool(native_port is not None and native_port.routed and native_port.hybrid_action
                       and name.startswith("action_head.model.transformer_blocks."))
        return bank.prepare((2,4,6,8) if alternate else widths)

    return make


def session_class():
    from flash_rt.models.groot_n17.slice_pipeline import GrootSlicePipeline

    class DynamicGroot(GrootSlicePipeline):
        """Preserve the West kernels and stage buffers while routing live residuals."""

        def prepare_dynamic(self):
            self.precision = "mixed"
            self._table = {step: self.conditioning(step) for step in range(4)}
            self.live_actions = torch.empty_like(self.raw_noise)
            self.encoded_state = torch.empty_like(self.dit[:1])
            self.current_residual = [torch.empty_like(self.dit) for _ in range(4)]
            self.prior_residual = [torch.empty_like(self.dit) for _ in range(2)]
            self.load_residual = torch.empty_like(self.dit)
            dynamic_paths = [name for name, widths in self.plan.items() if len(widths) > 1]
            self.signatures = [
                tuple((name, self.plan[name][step]) for name in sorted(dynamic_paths))
                for step in range(4)
            ]
            self.signature_hashes = [
                hashlib.sha256(json.dumps(row).encode()).hexdigest() for row in self.signatures
            ]
            self.denoise_width = [dict(row)["action_head.model.transformer_blocks.0.attn1.to_q"]
                                  for row in self.signatures]
            if self.denoise_width != [8, 4, 4, 8]:
                raise ValueError(f"Unexpected West denoising precision: {self.denoise_width}")
            self.query_cross_slots={}
            self.cross_ids=[]
            if os.environ.get("QG128_GROOT_QUERY_CROSS_KV")=="1":
                kv_names=[f"action_head.model.transformer_blocks.{2*j}.attn1.to_{kind}"
                          for j in range(16) for kind in ("k","v")]
                attn=self.front._dit_attn
                existing=(attn.dit_cross_K,attn.dit_cross_V)
                fingerprints={}
                for step in range(4):
                    signature=tuple(table[step] if len(table)>1 else table[0]
                                    for table in (self.plan[name] for name in kv_names))
                    if signature not in fingerprints:
                        index=len(fingerprints)
                        fingerprints[signature]=index
                        self.query_cross_slots[index]=(tuple([torch.empty_like(t) for t in group] for group in existing)
                                                       if index else existing)
                    self.cross_ids.append(fingerprints[signature])
                if self.cross_ids!=[0,1,1,0]:
                    raise ValueError(f"Unexpected cross-KV signature schedule {self.cross_ids}")
            self.prefix_fwd = self.prefix
            self.skips = []

        def audit_query_cross(self):
            if not self.query_cross_slots:
                return None
            attn=self.front._dit_attn
            previous=(attn.dit_cross_K,attn.dit_cross_V)
            scratch=tuple([torch.empty_like(t) for t in stage] for stage in previous)
            last_step=self.step
            exact=0
            max_abs=0.
            max_relative_rms=0.
            try:
                attn.dit_cross_K,attn.dit_cross_V=scratch
                for step,index in enumerate(self.cross_ids):
                    self.step=step
                    self.cross()
                    for bank,golden in zip(scratch,self.query_cross_slots[index],strict=True):
                        for j,(a,b) in enumerate(zip(bank,golden,strict=True)):
                            rows=(self.language,self.visual)[j%2].numel()
                            expected,actual=a[:rows].float(),b[:rows].float()
                            diff=(expected-actual).abs()
                            peak=float(diff.max())
                            scale=max(float(expected.square().mean().sqrt()),1.e-8)
                            relative=float(diff.square().mean().sqrt())/scale
                            if not relative<=0.001:
                                raise ValueError(("Same-query cross-KV differs from fresh projection",step,j,peak,relative))
                            exact+=int(peak==0.)
                            max_abs=max(max_abs,peak)
                            max_relative_rms=max(max_relative_rms,relative)
            finally:
                self.step=last_step
                attn.dit_cross_K,attn.dit_cross_V=previous
            return dict(step_slots=self.cross_ids, fresh_steps=[0,1], checked_readbacks=128,exact_readbacks=exact,
                        max_abs=max_abs,max_relative_rms=max_relative_rms,
                        extra_bytes=sum(t.nbytes for group in self.query_cross_slots[1] for t in group))

        def bits(self,name):
            native=getattr(self,"native_port",None)
            if (native is not None and native.hybrid_action and native.active_width is not None
                    and name.startswith("action_head.model.transformer_blocks.")):
                return native.active_width
            return super().bits(name)

        def run_op(self,name):
            graph=getattr(self,"route_capture",None)
            if graph is None:
                return super().run_op(name)
            stages={
                "qwen3vl_vit_forward":(24,self.vit,"backbone.model.model.visual.blocks","attn.qkv"),
                "qwen3vl_llm_forward":(16,self.llm,"backbone.model.model.language_model.layers","mlp.gate_proj"),
                "vl_self_attn_forward":(4,self.feat,"action_head.vl_self_attention.transformer_blocks","attn1.to_q"),
            }
            if name=="dit_forward":
                graph.split(f"denoise.{self.step}",self.dit,self.denoise_width[self.step],
                            lambda:super(DynamicGroot,self).run_op(name))
            elif name in stages:
                count,x,stem,suffix=stages[name]
                op,args=self.ops[name]
                for layer in range(count):
                    bit=self.bits(f"{stem}.{layer}.{suffix}")
                    graph.split(f"{name}.{layer}",x,bit,lambda:op(**args,layers_subset=[layer],
                                                                 stream=torch.cuda.current_stream().cuda_stream))
            else:
                super().run_op(name)

        def _projections(self):
            begin = time.perf_counter()
            super()._projections()
            torch.cuda.synchronize()
            self.quantization_and_prebind_s = time.perf_counter() - begin

        def prepare_gate_pairs(self,port):
            self.port_pairs={}
            self.port_pending=None
            dropped=0
            for gate,(name,(_,left),(n,k)) in list(self.banks.items()):
                if ".language_model.layers." not in gate or not gate.endswith(".mlp.gate_proj"):
                    continue
                up=gate.removesuffix("gate_proj")+"up_proj"
                up_name,(_,right),other_shape=self.banks[up]
                if self.plan[name]!=self.plan[up_name] or other_shape!=(n,k):
                    raise ValueError("Cannot pair Gate/Up of different shapes or selected widths")
                joined=port.join_pair(left,right)
                self.banks[gate]=(name,(None,joined),(n,k))
                self.banks[up]=(up_name,(None,joined),(n,k))
                # The joined bank owns these planes. Drop the two superseded
                # site references before any timing or graph capture.
                dropped+=left.words.nbytes+right.words.nbytes
                port.sites.pop(name)
                port.sites.pop(up_name)
                self.port_pairs[gate]=(up,True)
                self.port_pairs[up]=(up,False)
            if len(self.port_pairs)!=32:
                raise ValueError("Expected 16 language Gate/Up pairs")
            port.gate_word_bytes_dropped=dropped

        def fp16_output(self,ptr,rows,n):
            from flash_rt.models.groot_n17.slice_pipeline import _view
            return _view(ptr,rows,n)

        def launch(self,key,a,out):
            pairs=getattr(self,"port_pairs",{})
            if key not in pairs:
                return super().launch(key,a,out)
            expected,is_gate=pairs[key]
            name,(_,joint),(n,k)=self.banks[key]
            rows=a.numel()//k
            bits=self.bits(name)
            if self.trace is not None:
                self.trace.append((name,self.step,bits,rows,k,n,key))
            if is_gate:
                if self.port_pending is not None:
                    raise ValueError("Previous grouped Up result has not been consumed")
                x=a.bfloat16().contiguous()
                y=torch.empty((rows,2*n),dtype=torch.bfloat16,device=a.device)
                joint.launch_into(x.data_ptr(),y.data_ptr(),rows,bits,torch.cuda.current_stream().cuda_stream)
                out.copy_(y[:,:n])
                self.port_pending=(expected,a.data_ptr(),bits,y)
                return
            if self.port_pending is None or self.port_pending[:3]!=(key,a.data_ptr(),bits):
                raise ValueError("Up projection did not follow the matching Gate/Up invocation")
            out.copy_(self.port_pending[3][:,n:])
            self.port_pending=None

        def prefix(self):
            self.step = 0
            self.backbone()
            state = self.linear(
                "action_head.state_encoder.layer2",
                F.relu(self.linear("action_head.state_encoder.layer1", self.state)),
            )
            self.encoded_state.copy_(state)
            self.live_actions.copy_(self.raw_noise)

        def denoise(self, step, route, refresh_cross, save_residual):
            self.step = step
            if self.query_cross_slots:
                attn=self.front._dit_attn
                attn.dit_cross_K,attn.dit_cross_V=self.query_cross_slots[self.cross_ids[step]]
            if refresh_cross:
                self.cross()
            action_features = self.linear("action_head.action_encoder.W1", self.live_actions)
            action_features = self.linear(
                "action_head.action_encoder.W2", torch.cat((action_features, self.tau[step]), -1),
            )
            action_features = self.linear("action_head.action_encoder.W3", F.silu(action_features))
            self.dit[:1].copy_(self.encoded_state)
            self.dit[1:].copy_(action_features + self.front._ah_pos_embed_w[:40])
            if route == "compute":
                if save_residual:
                    self.before.copy_(self.dit)
                pairs, _ = self._table[step]
                weights = self.ops["dit_forward"][1]["weights"]
                weights["scale_msa"] = [first.data_ptr() for first, _ in pairs]
                weights["shift_msa"] = [second.data_ptr() for _, second in pairs]
                self.run_op("dit_forward")
                if save_residual:
                    self.current_residual[step].copy_(self.dit - self.before)
            else:
                # Keep the exact GPU scorer and real selected conditional slot.
                # The selected child applies the cached residual without running DiT.
                graph = getattr(self, "route_capture", None)

                def apply_residual():
                    self.dit.add_(self.load_residual)

                if graph is None:
                    apply_residual()
                else:
                    graph.split(f"denoise.{step}", self.dit, self.denoise_width[step], apply_residual)
            shift, scale = self._table[step][1]
            mod = F.layer_norm(self.dit, (1536,), eps=1e-5) * (1 + scale) + shift
            h = self.linear("action_head.model.proj_out_2", mod)[1:]
            h = self.linear("action_head.action_decoder.layer2",
                            F.relu(self.linear("action_head.action_decoder.layer1", h)))
            self.live_actions.add_(h * 0.25)

    return DynamicGroot


class Controller:
    def __init__(self, policy, runtime, setup, enabled):
        self.policy = policy
        self.runtime = runtime
        self.setup = setup
        self.enabled = enabled
        self.graphs = Graphs(runtime)
        self.clear()

    def clear(self):
        self.last = None
        self.bank = {}

    def timing_receipt(self):
        if self.graphs.timing:
            steps=[]
            for label in self.last_events["graph_replay_plan"][1:]:
                begin,end=self.graphs.denoise_events[tuple(label)]
                steps.append(begin.elapsed_time(end))
            return {**self.last_events,"gpu_denoise_ms":sum(steps),"gpu_denoise_steps_ms":steps}
        return self.last_events

    def query(self, item, rep, *, verify_io=False):
        m = self.runtime
        meta, observation, eps, robot_state = item
        if meta["query"] == 0:
            self.clear()
        self.graphs.query_audits.clear()
        prep = host_tensor(self.policy, observation)
        if not torch.equal(prep["input_ids"], self.setup["input_ids"]) or not torch.equal(
            prep["image_grid_thw"], self.setup["grid_thw"]
        ):
            raise ValueError("Frozen LIBERO query violates the West static prompt/geometry contract")
        m.raw_pixel.copy_(prep["pixel_values"])
        m.state.copy_(prep["state"].reshape_as(m.state))
        m.raw_noise.copy_(eps.reshape_as(m.raw_noise))
        m.last_io = None
        if verify_io:
            consumed = m.raw_noise.detach().cpu()
            if not torch.equal(consumed.bfloat16(), eps.reshape_as(consumed)):
                raise ValueError("BF16 frozen action noise is not preserved at the FP16 SBQ buffer")
            m.last_io = {
                "pixel_patch_sha256": digest(m.raw_pixel.cpu().view(torch.uint16).numpy()),
                "normalized_state_sha256": digest(m.state.cpu().view(torch.uint16).numpy()),
                "noise_fp16_sha256": digest(consumed.view(torch.uint16).numpy()),
            }
        self.solve(meta, rep, observation, robot_state)
        normalized = m.live_actions.float().cpu().numpy().reshape(1, 40, 132)
        decoded = self.policy.processor.decode_action(normalized, self.policy.embodiment_tag, observation["state"])
        action = action_array(self.policy, decoded)
        self.last_events["decoded_action_shape"] = list(action.shape)
        return action


    def solve(self, meta, rep, observation=None, robot_state=None):
        """Execute one preprocessed query through the shared prefix and denoising graphs."""
        m = self.runtime
        self.graphs.call(("prefix",), m.prefix_fwd)
        graph_labels = [["prefix"]]
        ctrl = self.last
        key = (rep, meta["sequence"], meta["instruction"], meta["query"], meta["frame"])
        contiguous = bool(ctrl and ctrl[0][:3] == key[:3]
                          and ctrl[0][3] + 1 == key[3] and ctrl[0][4] + 1 == key[4])
        observed = None
        if self.enabled and observation is not None and robot_state is not None:
            obs = [
                observation["video"][name][0, 0, ::18, ::24].astype(np.float32).reshape(-1)
                for name in ("wrist_image", "image")
            ]
            observed = (np.concatenate(obs) / 255.0, robot_state)
        distance = (
            [float(np.abs(a - b).mean() if j == 0 else np.abs(a - b).max())
             for j, (a, b) in enumerate(zip(observed, ctrl[1], strict=True))]
            if contiguous and observed is not None and ctrl[1] is not None else None
        )
        chunk_ok = bool(distance and distance[0] <= .10 and distance[1] <= .35)
        outgoing = {}
        real_steps = {}
        active_cross = None
        produced_cross=set()
        events = []
        for step, signature in enumerate(m.signature_hashes):
            route = "compute"
            source = None
            if self.enabled and chunk_ok and step in self.bank and self.bank[step]["signature"] == signature:
                route, source = "chunk", self.bank[step]
                m.load_residual.copy_(m.prior_residual[step])
            elif self.enabled and step - 1 in real_steps and real_steps[step - 1]["signature"] == signature:
                route, source = "step", real_steps[step - 1]
                m.load_residual.copy_(m.current_residual[step - 1])
            qwidth = m.plan["action_head.model.transformer_blocks.0.attn1.to_k"][step]
            cross_key=m.cross_ids[step] if m.query_cross_slots else qwidth
            refresh = route == "compute" and (cross_key not in produced_cross if m.query_cross_slots else qwidth != active_cross)
            if refresh:
                active_cross = qwidth
                produced_cross.add(cross_key)
            retain = self.enabled and route == "compute" and (
                step < 2 or step < 3 and m.signature_hashes[step + 1] == signature
            )
            label = ("denoise", step, route, refresh, retain)
            self.graphs.call(label, lambda: m.denoise(step, route, refresh, retain))
            graph_labels.append(list(label))
            here = {"rep": rep, "sequence": meta["sequence"], "query": meta["query"], "frame": meta["frame"],
                    "step": step, "bits": m.denoise_width[step], "signature": signature}
            if retain:
                real_steps[step] = here
                if step < 2:
                    outgoing[step] = here
            events.append({"step": step, "bits": m.denoise_width[step], "route": route, "source": source,
                           "signature": signature, "cross_kv_refresh": refresh,
                           "computed_blocks": 32 if route == "compute" else 0})
        for step in outgoing:
            m.prior_residual[step].copy_(m.current_residual[step])
        self.bank = outgoing
        self.last = (key, observed) if self.enabled else None
        self.last_events = {"events": events, "chunk_gate": chunk_ok, "chunk_distance": distance,
                            "action_slots": list(range(len(events))),
                            "fresh_dit_slots": [event["step"] for event in events if event["route"] == "compute"],
                            "internal_action_shape": list(m.live_actions.shape),
                            "graph_replay_count": len(graph_labels), "graph_replay_plan": graph_labels}


def paired_measure(session, payload, outputs, capture_count):
    arms = tuple(outputs)
    rows = {arm: [] for arm in outputs}
    actions = {arm: {} for arm in outputs}
    for audit in (False, True):
        session.graphs.use_audit = audit
        for rep in range(3):
            order = arms if rep % 2 == 0 else arms[::-1]
            for sequence_start in (0, 4):
                for arm in order:
                    session.enabled = arm == "D1"
                    for index in range(sequence_start, sequence_start + 4):
                        item = payload[index]
                        meta = item[0]
                        torch.cuda.synchronize()
                        start = time.perf_counter_ns()
                        action = session.query(item, rep)
                        torch.cuda.synchronize()
                        elapsed = (time.perf_counter_ns() - start) / 1e6
                        key = f"r{rep}_q{index}"
                        trace = session.timing_receipt()
                        if audit:
                            row = rows[arm][rep * len(payload) + index]
                            if row["events"] != trace["events"]:
                                raise ValueError(f"{arm} audit residual sources differ at {key}")
                            row["gpu_routed_slots"] = session.graphs.audited_slots()
                            row["gpu_routed_slot_count"] = len(row["gpu_routed_slots"])
                            row["action_audit_repeat_mae"] = float(np.abs(action - actions[arm][key]).mean())
                            continue
                        actions[arm][key] = action
                        row = {k: meta[k] for k in ("index", "sequence", "query", "frame", "seed")}
                        row.update(rep=rep, ms=elapsed, action=key, **trace)
                        rows[arm].append(row)
    session.graphs.use_audit = False
    if len(session.graphs.graphs) != capture_count:
        raise ValueError("A measured or audited request re-captured a model Graph")
    for arm, output in outputs.items():
        save(output / "samples.json", rows[arm])
        with (output / "samples.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[arm][0]))
            writer.writeheader()
            writer.writerows(rows[arm])
        np.savez_compressed(output / "actions.npz", **actions[arm])
    return rows, actions


def verify_routes(rows, arm):
    hits = Counter()
    fresh = {}
    for row in rows:
        if row["action_slots"] != [0, 1, 2, 3] or row["graph_replay_count"] != 5:
            raise ValueError(f"{arm} did not execute four action updates and five graph stages")
        if row["decoded_action_shape"] != [16, 7] or np.prod(row["internal_action_shape"]) != 40 * 132:
            raise ValueError(f"{arm} action geometry differs")
        for event, slot in zip(row["events"], row["gpu_routed_slots"][-4:], strict=True):
            step, bits, route = (event[key] for key in ("step", "bits", "route"))
            if (slot["slot"], slot["bits"]) != (f"denoise.{step}", bits):
                raise ValueError(f"{arm} recorded a different GPU branch at step {step}")
            hits[route] += 1
            key = (row["rep"], row["sequence"], row["query"], step)
            if route == "compute":
                if slot["execution"] != "model_compute" or not event["computed_blocks"] or event["source"]:
                    raise ValueError(f"{arm} computed slot evidence differs")
                fresh[key] = event
                continue
            source = event["source"]
            prior_step = step if route == "chunk" else step - 1
            prior_query = row["query"] - 1 if route == "chunk" else row["query"]
            prior_frame = row["frame"] - 1 if route == "chunk" else row["frame"]
            prior = fresh[(row["rep"], row["sequence"], prior_query, prior_step)]
            expected = dict(rep=row["rep"], sequence=row["sequence"], query=prior_query,
                            frame=prior_frame, step=prior_step, bits=prior["bits"],
                            signature=prior["signature"])
            if (slot["execution"] != "residual_add" or event["computed_blocks"] != 0 or source != expected
                    or source["signature"] != event["signature"] or source["bits"] != bits):
                raise ValueError(f"{arm} invalid {route} source {source}")
    if arm == "D1" and not (hits["step"] and hits["chunk"]):
        raise ValueError(f"D1 requires both residual routes, saw {hits}")
    if arm == "D2" and (hits["step"] or hits["chunk"] or hits["compute"] != len(rows) * 4):
        raise ValueError(f"D2 must run every DiT step, saw {hits}")
    return {name: hits[name] for name in ("compute", "step", "chunk")}


def trace_query(path, session, payload, index):
    session.clear()
    for i in range(index):
        session.query(payload[i], -4)
    receipt = profile(path, lambda: session.query(payload[index], -4), minimum_launches=5)
    with gzip.open(path, "rt") as stream:
        names = Counter(
            event.get("name", "") for event in json.load(stream)["traceEvents"] if event.get("cat") == "kernel"
        )
    score = sum(count for symbol, count in names.items() if "qg128_port_graph_cu" in symbol)
    fresh = sum(count for symbol, count in names.items() if symbol.startswith("ada_layer_norm_fp16_kernel("))
    expected = len(session.last_events["fresh_dit_slots"])
    if score != 48 or fresh != expected:
        raise ValueError(f"Trace should contain 48 scorer launches and {expected} fresh DiT starts, saw {score}/{fresh}")
    return {**receipt, "query_index": index, "score_kernel_launches": score, "fresh_dit_kernel_starts": fresh,
            "events": session.last_events["events"]}


def prepare_runtime(checkpoint, aux, *, audit_output=None):
    """Build the same QG128 banks and frontend used by the released replay."""
    plan = json.loads(PLAN_PATH.read_text())
    encodings = []
    from flash_rt.frontends.torch.groot_n17_rtx_fp16 import GrootN17TorchFrontendRtxFP16

    frontend_cls = GrootN17TorchFrontendRtxFP16
    setup_times = {}
    native_port = None
    if os.environ.get("QG128_PORT_MODE") == "full":
        from qg128_native_port import NativePort, PortBank

        if os.environ.get("QMQ_FRAGMENT_MODEL") == "groot":
            from qmq_native_fragment import install

            install(NativePort, PortBank)
        native_port = NativePort()
    else:
        raise ValueError("D1 and D2 must both use the exact-v8 real GPU router")

    def timed(method, name):
        def record(*args, **kwargs):
            begin = time.perf_counter()
            result = method(*args, **kwargs)
            torch.cuda.synchronize()
            setup_times[name] = time.perf_counter() - begin
            return result
        return record

    begin = time.perf_counter()
    with patch.object(frontend_cls, "__init__", timed(frontend_cls.__init__, "west_weight_load_s")), patch.object(
        frontend_cls, "set_prompt", timed(frontend_cls.set_prompt, "west_native_setup_s")
    ):
        runtime = session_class()(checkpoint, aux, plan, bank_factory(encodings,native_port))
    if native_port is not None:
        if os.environ.get("QG128_PORT_GROUP_GATE")=="1":
            runtime.prepare_gate_pairs(native_port)
        native_port.freeze()
        runtime.native_port=native_port
        if native_port.fused:
            from qg128_port_model_fusions import groot_fusions
            groot_fusions(runtime)
    precompute = time.perf_counter()
    runtime.prepare_dynamic()
    torch.cuda.synchronize()
    if os.environ.get("QG128_GROOT_AUDIT_VECTOR")=="1":
        from check_qg128_vector import verify_banks
        from qg128_native_port import PortBank

        banks={}
        for name,(_,bank),_ in runtime.banks.values():
            if isinstance(bank,PortBank):
                banks.setdefault(id(bank),(name,bank))
        original=Path(os.environ["QG128_PORT"])/"build/libpi05_qg128_stream.so"
        comparisons=verify_banks(banks.values(),original)
        if audit_output is not None:
            save(audit_output/"real-vector-packets.json",comparisons)
        if any(row["weight_mismatches"] or row["scale_mismatches"] for row in comparisons):
            raise ValueError("Real QG128 vector packets differ from the archived transcode")
    setup_times.update(quantization_and_prebind_s=runtime.quantization_and_prebind_s,
                       precompute_s=time.perf_counter() - precompute)
    prepare = time.perf_counter() - begin
    return runtime, plan, encodings, setup_times, prepare


class GrootSession:
    """Run a released GR00T arm for one fixed prompt and camera geometry."""

    REQUIRED_AUX = (
        "input_ids", "llm_input_embeds", "pixel_features", "grid_thw",
        "visual_pos_masks", "rope_cos", "rope_sin", "pixel_values", "interpolated_pos",
        "state_normalized",
    )

    def __init__(self, spec):
        tag = spec.get("embodiment_tag") or "libero_sim"
        if tag != "libero_sim":
            raise ValueError(f"RTX GR00T supports the qualified libero_sim embodiment, got {tag!r}")
        if spec.get("num_views", 2) != 2:
            raise ValueError("RTX GR00T requires the qualified two-camera geometry")
        arm = spec.get("arm", "D2")
        if arm not in ("D1", "D2"):
            raise ValueError("GR00T QMQ requires D1 or D2")
        self.enabled = arm == "D1"
        self.checkpoint = Path(spec["checkpoint"]).resolve(strict=True)
        if not self.checkpoint.is_dir():
            raise ValueError("GR00T checkpoint must be a local model directory")
        backend = "fragment" if os.environ.get("QMQ_FRAGMENT_MODEL") == "groot" else "nvfp4"
        if spec.get("backend", backend) != backend:
            raise ValueError(f"GR00T staged {backend}, but the session requested {spec['backend']}")
        router = spec.get("router", "archived")
        if router not in ("archived", "live"):
            raise ValueError(f"Unknown GR00T router mode {router!r}")
        if self.enabled and router == "live":
            raise ValueError("GR00T D1 reuse requires the verified exact-v8 locked width plan")
        self.live = router == "live"
        self.calibration = {}
        if self.live:
            if not spec.get("router_calibration"):
                raise ValueError("Live GR00T routing requires a matching router_calibration receipt")
            table = json.loads(Path(spec["router_calibration"]).read_text(encoding="utf-8"))
            for labels, cuts in zip(table["graph_labels"], table["cuts"], strict=True):
                for label, row in zip(labels, cuts, strict=True):
                    if label in self.calibration or len(row) != 3:
                        raise ValueError("Invalid GR00T router calibration slot")
                    self.calibration[label] = row
            if len(self.calibration) != 48:
                raise ValueError("GR00T router calibration must supply 48 physical route slots")
        self.controller = None
        self.prompt = None
        self.queries = 0
        self.previous = None

    @torch.inference_mode()
    def set_prompt(self, prompt=None, *, aux=None):
        if aux is None:
            raise ValueError("GR00T set_prompt requires model-ready camera, prompt and state auxiliaries")
        prompt = prompt if prompt is not None else aux.get("metadata", {}).get("instruction")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Supply the prompt or aux['metadata']['instruction']")
        missing = [field for field in self.REQUIRED_AUX if field not in aux]
        if missing:
            raise ValueError(f"Missing GR00T model auxiliaries: {', '.join(missing)}")
        packets = {field: torch.as_tensor(aux[field]) for field in self.REQUIRED_AUX}
        if tuple(packets["grid_thw"].shape) != (2, 3):
            raise ValueError("GR00T expects two [time, height, width] camera grids")
        if tuple(packets["state_normalized"].shape) != (1, 1, 132):
            raise ValueError("GR00T expects one normalized state tensor of shape [1, 1, 132]")
        if self.controller is not None:
            if prompt != self.prompt:
                raise ValueError("Create a new GR00T session to capture a different prompt")
            self.verify_prompt(packets)
            return
        packets["metadata"] = {"instruction": prompt}
        runtime, _, _, _, _ = prepare_runtime(self.checkpoint, packets)
        self.controller = Controller(None, runtime, packets, enabled=self.enabled)
        self.controller.graphs.calibration_by_slot.update(self.calibration)
        self.controller.graphs.live = self.live
        self.prompt = prompt
        self.input_ids = packets["input_ids"].detach().cpu().clone()
        self.grid = packets["grid_thw"].detach().cpu().clone()

    def verify_prompt(self, aux):
        if "input_ids" not in aux or "grid_thw" not in aux:
            raise ValueError("GR00T query requires input_ids and grid_thw auxiliaries")
        if not torch.equal(torch.as_tensor(aux["input_ids"]).cpu(), self.input_ids) or not torch.equal(
                torch.as_tensor(aux["grid_thw"]).cpu(), self.grid):
            raise ValueError("GR00T query must preserve the captured prompt token IDs and camera grid")
        if aux.get("metadata", {}).get("instruction", self.prompt) != self.prompt:
            raise ValueError("GR00T query instruction differs from the captured prompt")

    @torch.inference_mode()
    def infer(self, state, *, aux, initial_noise=None, sequence=None, frame=None, observation=None, robot_state=None):
        normalized = torch.as_tensor(state)
        if tuple(normalized.shape) != (1, 1, 132):
            raise ValueError("GR00T expects one normalized state tensor of shape [1, 1, 132]")
        if self.controller is None:
            self.set_prompt(aux={**aux, "state_normalized": normalized})
        self.verify_prompt(aux)
        runtime = self.controller.runtime
        pixels = torch.as_tensor(aux["pixel_values"])
        if pixels.shape != runtime.raw_pixel.shape:
            raise ValueError("GR00T query camera patches differ from the captured geometry")
        if initial_noise is None:
            noise = torch.randn((1, 40, 132), device=runtime.raw_noise.device, dtype=torch.float32)
        else:
            noise = torch.as_tensor(initial_noise)
            if tuple(noise.shape) not in ((40, 132), (1, 40, 132)):
                raise ValueError("GR00T initial_noise must have shape [40, 132] or [1, 40, 132]")
        runtime.raw_pixel.copy_(pixels)
        runtime.state.copy_(normalized.reshape_as(runtime.state))
        runtime.raw_noise.copy_(noise.bfloat16().reshape_as(runtime.raw_noise))
        if self.enabled:
            if (observation is None) != (robot_state is None):
                raise ValueError("Supply both raw camera observation and robot_state for GR00T cross-query reuse")
            if observation is not None:
                cameras = {name: np.asarray(observation["video"][name]) for name in ("image", "wrist_image")}
                if any(image.ndim != 5 or image.shape[:2] != (1, 1) or image.shape[-1] != 3
                       or image.dtype != np.uint8 or not image.size for image in cameras.values()):
                    raise ValueError("GR00T D1 needs two raw [1,1,H,W,3] RGB uint8 views for the cross-query gate")
                observation = {"video": cameras}
                robot_state = np.asarray(robot_state, dtype=np.float32)
                if robot_state.shape != (8,) or not np.isfinite(robot_state).all():
                    raise ValueError("GR00T D1 cross-query gate expects eight finite raw state values")
            if frame is not None and (not isinstance(frame, (int, np.integer)) or frame < 0):
                raise ValueError("GR00T frame must be a nonnegative integer")
            previous = self.previous
            contiguous = (previous is not None and sequence is not None and frame is not None and observation is not None
                          and sequence == previous[0] and frame == previous[1] + 1)
            query = previous[2] + 1 if contiguous else 0
            if not contiguous:
                self.controller.clear()
            meta = {"sequence": sequence, "instruction": self.prompt, "query": query, "frame": frame}
            try:
                self.controller.solve(meta, 0, observation, robot_state)
            except Exception:
                self.controller.clear()
                self.previous = None
                raise
            self.previous = (sequence, int(frame), query) if frame is not None and observation is not None else None
        else:
            meta = {"sequence": "SDK", "instruction": self.prompt, "query": self.queries, "frame": self.queries}
            self.controller.solve(meta, 0)
        self.queries += 1
        return runtime.live_actions.reshape(1, 40, 132).float().cpu()


def load_session(spec):
    return GrootSession(spec)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("attempt", type=Path)
    a = parser.parse_args()
    if torch.cuda.get_device_name() != "NVIDIA GeForce RTX 5090":
        raise ValueError("The GR00T SBQ adapter requires a physical RTX 5090")
    torch.set_num_threads(1)
    start = time.perf_counter()
    policy, load_info = load_policy(CHECKPOINT)
    payload, archive_hash = requests(a.run, policy)
    source_load = time.perf_counter() - start
    begin = time.perf_counter()
    aux = release_aux(policy, payload[0][1])
    policy.model = None
    torch.cuda.empty_cache()
    aux_s = time.perf_counter() - begin
    runtime, plan, encodings, setup_times, prepare = prepare_runtime(CHECKPOINT, aux, audit_output=a.attempt)
    native_port = runtime.native_port
    west_pipeline = WEST_SOURCE / "flash_rt/models/groot_n17/slice_pipeline.py"
    installation = {
        "workspace": str(WEST),
        "West_pipeline_sha256": file_digest(west_pipeline),
        "West_plan_sha256": file_digest(PLAN_PATH),
        "packed_banks": encodings,
        "per_projection_plan": plan,
        "action_step_widths": runtime.denoise_width,
        "fragment_catalog_sha256": file_digest(Path(os.environ["FLASHRT_FRAGMENT_CATALOG"])),
        "dense_boundaries": ["visual patch projection"],
    }
    installation["qg128_native_port"] = native_port.layers
    installation["qg128_native_gate_pairs"] = len(runtime.port_pairs) // 2
    only_arm = os.environ.get("QMQ_ONLY_ARM")
    if only_arm not in (None, "D1", "D2"):
        raise ValueError("QMQ_ONLY_ARM must be D1 or D2")
    arms = (only_arm,) if only_arm else ("D2", "D1")
    outputs = {arm: a.attempt / arm for arm in arms}
    for out in outputs.values():
        out.mkdir()
        save(out / "installation.json", installation)

    session = Controller(policy, runtime, aux, enabled=(only_arm == "D1"))
    begin = time.perf_counter()
    io = []
    for item in payload:
        session.query(item, -1, verify_io=True)
        io.append(runtime.last_io)
    original = session.query(payload[0], -2)
    _, observation, noise, state = payload[0]
    changed_observation = {**observation, "video": payload[-1][1]["video"]}
    changed = session.query((payload[0][0], changed_observation, noise, state), -2)
    repeated = session.query(payload[0], -2)
    camera_delta = float(np.abs(original - changed).mean())
    if camera_delta <= float(np.abs(original - repeated).mean()):
        raise ValueError("New pixels did not enter the captured West backbone")
    print(f"Exact-v8 {arms[0]} captured and frozen inputs verified", flush=True)

    graphs = session.graphs
    if "D2" in outputs:
        from qg128_port_calibration import calibration

        graphs.use_audit = True
        try:
            proof = calibration("groot", a.run, payload, lambda: (
                list(graphs.graphs.values()), graphs.route_proofs
            ), lambda item: session.query(item, -3))
            for labels, cuts in zip(proof["graph_labels"], proof["cuts"], strict=True):
                graphs.calibration_by_slot.update(zip(labels, cuts, strict=True))
            save(a.attempt / "router-calibration.json", proof)
        finally:
            graphs.use_audit = False

    if "D1" in outputs:
        session.enabled = True
        for item in payload:
            session.query(item, -1)
    compile_capture_and_warmup = time.perf_counter() - begin
    capture_count = len(graphs.graphs)
    print(f"Warmup complete with {capture_count} CUDA Graphs", flush=True)
    rows, actions = paired_measure(session, payload, outputs, capture_count)
    if len(actions) == 2:
        action_errors = []
        for key, value in actions["D1"].items():
            diff = np.abs(value - actions["D2"][key])
            action_errors.append(dict(sample=key, mae=float(diff.mean()), rmse=float(np.sqrt(np.mean(diff ** 2))),
                                      max_abs=float(diff.max())))
        save(a.attempt / "paired-actions.json", dict(reference="D2", samples=action_errors,
             mean_mae=float(np.mean([row["mae"] for row in action_errors])),
             max_abs=float(max(row["max_abs"] for row in action_errors))))

    for arm, out in outputs.items():
        session.enabled = arm == "D1"
        hits = verify_routes(rows[arm], arm)
        cross_index = next((row["index"] for row in rows.get("D1", []) if any(
            event["route"] == "chunk" for event in row["events"]
        )), 1)
        cross_trace = trace_query(out / "graph-trace.json.gz", session, payload, cross_index)
        start_trace = trace_query(out / "graph-trace-sequence-start.json.gz", session, payload, 0)
        if capture_count != len(graphs.graphs):
            raise ValueError("Profiling re-captured a model Graph")
        for captured in graphs.graphs.values():
            captured.check_replays()
        config = {
            "model": "groot",
            "arm": arm,
            "implementation": "exact-v8 West GrootSlicePipeline with locked live GPU router",
            "gpu": torch.cuda.get_device_name(),
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "embodiment": "libero_sim",
            "denoise_steps": 4,
            "internal_action_shape": [40, 132],
            "decoded_action_shape": [16, 7],
            "checkpoint_manifest_sha256": file_digest(CHECKPOINT / "manifest.json"),
            "libero_request_archive_sha256": archive_hash,
            "observation_hashes": [row[0] for row in payload],
            "consumed_source_io": io,
            "noise_conversion": "frozen FP32 to common BF16 values and exact widening to West FP16 storage",
            "quantized_operands": "single QG128 bank per projection, native exact-v8 and A16 shape fallbacks",
            "reuse_enabled": session.enabled,
            "reuse_hits": {name: hits[name] for name in ("step", "chunk")},
            "computed_denoise_steps": hits["compute"],
            "gpu_routed_slots_per_query": 48,
            "gpu_slot_receipts": "second real CUDA Graph pass with device branch receipts, outside latency window",
            "locked_denoise_widths": runtime.denoise_width,
            "measurement_boundary": "decoded CPU observation to decoded CPU action",
            "sample_order": "frozen order within each sequence; paired arms alternate first across repetitions",
            "native_source_preparation_load_s": source_load,
            "first_query_offline_aux_s": aux_s,
            "west_weight_load_projection_prepare_and_precompute_s": prepare,
            "setup_phase_timing": setup_times,
            "cuda_graph_capture_s": sum(g["capture_s"] for g in graphs.captures),
            "compile_capture_and_warmup_s": compile_capture_and_warmup,
            "graph_captures": capture_count,
            "native_loading_info": load_info,
            "camera_change_only_action_mae": camera_delta,
            "trace_cross_request": cross_trace,
            "trace_sequence_start": start_trace,
            "cuda_graph_launches": cross_trace["cuda_graph_launches"],
        }
        save(out / "config.json", config)
        save(out / "actual_graph_dispatch.json", graphs.captures)
        save(out / "denoise-optimization.json", native_port.denoise_receipt())
        save_status(out, rows[arm], arm)

    if "D2" in outputs and os.environ.get("QMQ_LIVE_ROUTER") == "1":
        import live_probe

        live_probe.groot(a.attempt, session, payload)


if __name__ == "__main__":
    main()
