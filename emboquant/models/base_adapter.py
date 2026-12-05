"""Model-independent streaming, calibration, graph replay and query-boundary logic."""

from collections import Counter
from collections.abc import Mapping
from functools import partial
from fnmatch import fnmatchcase
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from ..checkpoint import audit_slice_banks
from ..config import ComputeConfig, ENGINE_IDS, ThorTuningConfig
from ..model_config import load_model_config
from ..reuse import AlternatingDenoisingReuse, HierarchicalReuseController, VLMDepthReuse
from ..graph_runtime import FlatGraphRunner, GraphStage, StaticWorkspaceArena, run_with_activation_window
from ..producer import produce_into
from ..residual_slice import FusedGateUpSliceLinear, ResidualSliceLinear
from ..router import RMSCrestRouter, build_router, split_slot
from ..tuner import KernelChoice, ShapeKernelTuner
from .libero_io import QueryResult
from .weights import AdapterWeights


ROOT = Path(__file__).resolve().parents[2]
_ENGINE_NAMES = {code: name for name, code in ENGINE_IDS.items()}


class EmboQuantModelAdapter(nn.Module):
    """Subclasses implement input staging, prefix computation and the denoiser."""

    depth_arena_mib = 9
    preserve_native_weight_dtype = False

    def __init__(self, config, device="cuda"):
        super().__init__()
        self.config = load_model_config(config, self.model_name)
        self.model_config = self.config["models"][self.model_name]
        with torch.cuda.device(device):
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.tuning = self.config.get("tuning", {})
        if "kernel_tuning" in self.config:
            self.tuner = ShapeKernelTuner.load(
                self.config["kernel_tuning"], model_tuning=True,
                prefer_lifted=self.tuning.get("prefer_lifted", False),
                prefer_a8=self.tuning.get("prefer_a8", False),
            )
        else:
            self.tuner = ShapeKernelTuner.load(ROOT / "configs/kernel_tuning.json", fallback=KernelChoice("quad"))
        self.weights = AdapterWeights(self.checkpoint_weights_path(), self.fusion_groups, device=self.device,
                                     chunk_rows=self.config["slice"]["streaming_load_chunk_rows"],
                                     interleave_gate_up=self.tuning.get("interleave_gate_up", False),
                                     preserve_native_dtype=self.preserve_native_weight_dtype,
                                     weight_clip_ratio=self.config["slice"].get("weight_clip_ratio"),
                                     hadamard=self.tuning.get("hadamard"))
        # Model profiles may retain A8 for individual DiT projection roles
        # whose A4 candidate misses the end-to-end cosine floor.
        self.action_a8_roles = tuple(self.tuning.get("action_a8_roles", ()))
        depth_config = self.config.get("vlm_depth_reuse")
        # A ninth MiB holds GR00T's VLSA pair when all three towers are calibrated.
        self.arena = StaticWorkspaceArena((self.depth_arena_mib if depth_config else 8) << 20, device=self.device)
        self.register_buffer("_arena_storage", self.arena.storage, persistent=False)
        layers, rows, hidden, steps = self.reuse_shape
        reuse_config = self.config["reuse"]["denoising_sublayer_reuse"]
        self.anchors = tuple(reuse_config[f"default_anchor_steps_{steps}"])
        if not reuse_config["enabled_in_d1"] or reuse_config["enabled_in_d2"]:
            raise ValueError("D1 must enable alternating denoising reuse and D2 must disable it")
        boundary_config = self.config["reuse"]["action_boundary_reuse"]
        self.reuse = HierarchicalReuseController(
            AlternatingDenoisingReuse(layers, rows, hidden, steps=steps, anchors=self.anchors, arena=self.arena,
                                   ffn_only=self.tuning.get("ffn_only_cache", False)),
            threshold_deg=boundary_config["angle_threshold_deg"],
            min_executed_steps=boundary_config["min_executed_steps"])
        self.vlm_depth = VLMDepthReuse(depth_config, arena=self.arena) if depth_config else None
        self.router = None
        self.step = None
        self._running_action = False
        self._scores = None
        self._occurrences = Counter()
        self._hot_candidates = None
        self._producer_scratch = {}
        self.graphs = {}
        self._graph_slots = {}
        self.graph_dispatch = {}
        self._dispatch = None
        self._last_slots = ()
        self._last_chunk = None
        self._recording = None
        self._capturing = False
        self._events = tuple(torch.cuda.Event(enable_timing=True) for _ in range(3))
        self.register_buffer("_warm_thresholds", torch.zeros(3, device=self.device))
        self.register_buffer("_warm_force", torch.full((1,), 8, device=self.device, dtype=torch.int32))
        self.setup()
        self._seal_inventory()
        self.load_audit = audit_slice_banks(self)

    def _seal_inventory(self):
        # The frontend creates persistent input, KV and graph-output buffers only
        # at setup/calibration/capture. Replay must never grow this inventory.
        self._buffer_inventory = {
            k: (v.untyped_storage().data_ptr(), tuple(v.shape), v.dtype)
            for k, v in self.named_buffers(remove_duplicate=False)
        }

    def verify_inventory(self):
        current = {k: (v.untyped_storage().data_ptr(), tuple(v.shape), v.dtype)
                   for k, v in self.named_buffers(remove_duplicate=False)}
        if current != self._buffer_inventory:
            raise ValueError("unexpected registered adapter buffers or changed weight storage")

    def fusion_groups(self, keys):
        return ()

    def checkpoint_weights_path(self):
        return self.model_config["checkpoint"]

    def weight(self, name):
        return self.weights[name]

    def _shared_zeros(self, side_stream, down, kind, shape, rows):
        # The producer resets its own arrival counter at the end of each run.
        # Key SFA by the exact row count so unwritten padding always stays zero.
        key = (side_stream, down, kind, shape, rows)
        name = self._producer_scratch.get(key)
        if name is None:
            name = f"_producer_scratch_{len(self._producer_scratch)}"
            scratch = torch.zeros(shape, device=self.device, dtype=torch.uint8)
            self.register_buffer(name, scratch, persistent=False)
            self._producer_scratch[key] = name
            if hasattr(self, "_buffer_inventory"):
                self._buffer_inventory[name] = (scratch.untyped_storage().data_ptr(), tuple(shape), scratch.dtype)
        return getattr(self, name)

    def _options(self, name, anchor):
        # Distinguish shared modules invoked twice in one step and the two CFG passes.
        key = f"{self.step}/{name}"
        i = self._occurrences[key]
        self._occurrences[key] += 1
        key = f"{key}/{i}"
        if self.router is None:
            options = dict(thresholds=self._warm_thresholds, forced_bits=self._warm_force)
        else:
            options = self.router.producer_options(key, anchor=anchor)
            if self._recording is not None:
                self._recording.append(self.router.route_index(key, anchor))
        options["model_fp4"] = self.tuning.get("vector_fp4_producer", False)
        options["persistent_rows"] = self.tuning.get("persistent_row_producer", False)
        if self.tuning.get("skip_forced_route_scores", False) and self._scores is None:
            options["score_forced_routes"] = False
        if self.tuning.get("reuse_producer_scratch"):
            side = getattr(self, "vision_stream", None)
            on_side = side is not None and side == torch.cuda.current_stream(self.device)
            options["shared_zeros"] = partial(self._shared_zeros, on_side, name.endswith("/down"))
        return key, options

    def _score(self, key, producer):
        # Each producer summary holds the sum of squares and the absolute maximum.
        # Reduce these only during offline calibration, without retaining activations.
        m, k = producer.x.shape
        rows = producer.workspace[:8 * producer.summary_count].view(torch.float32).reshape(-1, 2)
        rms = (rows[:, 0].sum() / (m * k)).sqrt()
        crest = torch.where(rms > 0, rows[:, 1].max() / rms, 0.)
        self._scores[key] = torch.stack((rms, crest))

    @property
    def _live_routing(self):
        return self.router is not None and self.router.policy.requires_activation and not self._capturing

    def use_unary_epilogue(self, scope: str) -> bool:
        cfg = self.tuning.get("unary_gemm_epilogue", False)
        if isinstance(cfg, bool):
            return cfg
        if isinstance(cfg, (list, tuple, set, frozenset)):
            return scope in cfg or "*" in cfg
        raise ValueError("tuning.unary_gemm_epilogue must be a bool or list of scopes")

    def project(self, name, x, *, mode="identity", activation="identity", anchor=False,
                out=None, residual=None, round_residual=False,
                output_rows=None, shared_route=None, return_route=False,
                **producer_options):
        layer = self.weights[name]
        if not isinstance(layer, ResidualSliceLinear):
            raise ValueError(f"{name} is not a routable projection")
        if self._hot_candidates is not None:
            self._hot_candidates[name] = layer.planes
        gated = isinstance(layer, FusedGateUpSliceLinear)
        if shared_route is not None:
            if gated:
                raise ValueError("shared_route does not support FusedGateUpSliceLinear")
            key = None
            options = dict(
                thresholds=self._warm_thresholds,
                forced_bits=self._warm_force,
                model_fp4=self.tuning.get("vector_fp4_producer", False),
                persistent_rows=self.tuning.get("persistent_row_producer", False),
            )
            if self.tuning.get("skip_forced_route_scores", False) and self._scores is None:
                options["score_forced_routes"] = False
            if self.tuning.get("reuse_producer_scratch"):
                side = getattr(self, "vision_stream", None)
                on_side = side is not None and side == torch.cuda.current_stream(self.device)
                options["shared_zeros"] = partial(self._shared_zeros, on_side, name.endswith("/down"))
        else:
            key, options = self._options(name, anchor)
        options.update(producer_options)
        live = self._live_routing
        if live and mode != "identity" and shared_route is None:
            options["value_out"] = True
        rows = x.size(0)
        out_features = (output_rows[1] - output_rows[0]) if output_rows is not None else layer.out_features
        args = {}
        if output_rows is not None:
            args["output_rows"] = output_rows
        if shared_route is not None:
            args["route"] = shared_route
        if activation != "identity":
            if gated:
                args["down_compute"] = ComputeConfig("auto", activation)
            else:
                args["compute"] = ComputeConfig("auto", activation)
        if out is not None:
            args["down_out" if gated and residual is not None else "out"] = out
        if residual is not None:
            args["down_residual" if gated else "residual"] = residual
        if round_residual:
            args["round_residual"] = True
        if gated:
            down_name = name + "/down"
            down_key, args["down_options"] = self._options(down_name, anchor)
            if live:
                args["down_options"]["value_out"] = True
        if (self.action_a8_roles and self._running_action and (rows == 10 or 32 <= rows < 64)
                and (not gated or not layer.interleave_gate_up)):
            if any(fnmatchcase(name, pattern) for pattern in self.action_a8_roles):
                shape = (rows, out_features, layer.in_features)
                choice = self.tuner.choose(
                    shape,
                    activation="identity" if gated else activation,
                    activation_layout="int8_quad",
                )
                args.update(
                    compute=ComputeConfig(choice.engine, "identity" if gated else activation),
                    tuning=ThorTuningConfig(choice.cta_group),
                )
            if gated and any(fnmatchcase(down_name, pattern) for pattern in self.action_a8_roles):
                shape = (rows, layer.down.out_features, layer.down.in_features)
                choice = self.tuner.choose(shape, activation=activation, activation_layout="int8_quad")
                args["down_compute"] = ComputeConfig(choice.engine, activation)
        plan = layer.prepare(x, mode=mode, producer_options=options, tuner=self.tuner, **args)
        if self._dispatch is not None:
            if gated:
                self._record_gemm(name, plan.gate_up.gemm)
                self._record_gemm(down_name, plan.down.gemm)
            else:
                self._record_gemm(name, plan.gemm)
        prefix = self.tuning.get("activation_l2_prefix")
        if live:
            linear = plan.gate_up if gated else plan
            produce_into(linear.producer)
            if shared_route is None:
                self.router.select_live(key, linear.producer, anchor=anchor)
            if not gated:
                res = linear.run_gemm()
                return (res, linear.gemm.route) if return_route else res
            linear.run_gemm()
            plan.produce_activation()
            self.router.select_live(down_key, plan.activation, anchor=anchor)
            res = plan.down.run_gemm()
            return (res, plan.down.gemm.route) if return_route else res
        if prefix and name.startswith(prefix) and self._recording is not None:
            result = run_with_activation_window(plan)
        else:
            result = self.run_projection(name, layer, plan)
        if self._scores is not None and shared_route is None:
            if gated:
                self._score(key, plan.gate_up.producer)
                self._score(down_key, plan.activation)
            else:
                self._score(key, plan.producer)
        if return_route:
            route_tensor = plan.gate_up.gemm.route if gated else plan.gemm.route
            return result, route_tensor
        return result

    def run_projection(self, name, layer, plan):
        return plan.run()

    def _record_gemm(self, name, plan):
        args = plan._args
        shape = (args.m, args.n, args.k)
        engine = _ENGINE_NAMES[args.engine]
        shape_key = "x".join(map(str, shape))
        profiled = any(ENGINE_IDS[entry["engine"]] == args.engine and entry.get("cta_group", 1) == args.cta_group
                       for entry in self.tuner.table.get(shape_key, ()))
        if engine in ("gate_up_e0m3", "persistent_gate_up_e0m3"):
            profiled = (shape_key in self.tuner.gate_up_shapes and
                        self.tuner.gate_up_engines.get(shape_key, "gate_up_e0m3") == engine)
        self._dispatch[name, shape_key, engine, args.cta_group, profiled] += 1

    def _prefix(self):
        self.step = None
        self._occurrences.clear()
        if self.vlm_depth is not None:
            self.vlm_depth.begin_prefix()
        self.vision_language()

    def _action(self, mode):
        self.step = None
        self._occurrences.clear()
        self.reuse.denoising.begin_query()
        self._running_action = True
        try:
            return self.action(mode)
        finally:
            self._running_action = False

    def _precision_anchor(self, step, mode):
        # A full D2 step can use its calibrated route when no cached branch
        # will carry this step's approximation forward.
        return step in self.anchors and (mode != "D2" or self.tuning.get("d2_anchor_floor", True))

    @torch.inference_mode()
    def calibrate(self, observations, *, reserve_layout=False):
        obs = tuple(observations)
        if self.graphs or len(obs) != 8 or len({q.id for q in obs}) != 8:
            raise ValueError("calibrate on eight distinct observations before capture")
        self.verify_inventory()
        self.router = None
        self._warm_force.fill_(8)
        if self.vlm_depth is not None:
            self.vlm_depth.abort_calibration()

        def scores():
            try:
                for q in obs:
                    self._scores = {}
                    if reserve_layout:
                        layout = self.query_layout(q)
                        if layout != getattr(self, "current_query_layout", None):
                            self.reserve_query_layout(layout)
                    self.stage_inputs(q)
                    self._prefix()
                    self._action("D2")
                    yield self._scores
            finally:
                self._scores = None

        spec = self.config.get("router")
        if isinstance(spec, Mapping):
            spec = dict(spec)
            for key in ("mode", "calibration_queries", "fused_into_producer"):
                spec.pop(key, None)
        policy = build_router(spec)
        self._default_router = policy
        calibration_policy = (
            policy if isinstance(policy, RMSCrestRouter) and not policy.requires_activation else RMSCrestRouter()
        )
        # Bootstrap from a W8 pass, then observe the same eight queries once
        # with live routing. Later layers see progressively quantized upstream
        # activations during deployment. Neither pass reads native actions.
        def calibrate_router():
            return RMSCrestRouter.calibrate(
                scores(), device=self.device, precomputed_scores=True, separate_anchors=True,
                policy=calibration_policy, family_floor=self._router_family_floor,
            )

        self.router = calibrate_router()
        if self.vlm_depth is None:
            self.router = calibrate_router()
        else:
            self.vlm_depth.begin_calibration()
            try:
                self._apply_depth_floors()
                self.router = calibrate_router()
                self.vlm_depth.finish_calibration()
            except BaseException:
                self.vlm_depth.abort_calibration()
                raise
            self._apply_depth_floors()
        if policy is not calibration_policy:
            self.router.activate(policy, family_floor=self._router_family_floor)
        for attr in ("route_bits", "forced_bits", "thresholds", "crest_weight"):
            self.register_buffer("_router_" + attr, getattr(self.router, attr), persistent=False)
        self._seal_inventory()
        return self.router

    def _apply_depth_floors(self):
        floors = {}
        for key in self.router.slots:
            if key.startswith("None/"):
                _, name = split_slot(key)
                bits = self.vlm_depth.precision_floor(name)
                if bits > 2:
                    floors[key] = bits
        self.router.set_slot_min_bits(floors)

    def _router_family_floor(self, policy, slot):
        return 2

    @torch.inference_mode()
    def set_router(self, router=None):
        """Replace the routing policy without changing captured device addresses."""
        if self.router is None:
            raise RuntimeError("calibrate the adapter before replacing its router")
        policy = self._default_router if router is None else build_router(router)
        self.router.activate(policy, family_floor=self._router_family_floor)
        self.reset_sequence()

    @torch.inference_mode()
    def capture(self, query):
        if self.router is None or self.graphs:
            raise RuntimeError("capture requires a calibrated, uncaptured adapter")
        self._capturing = True
        try:
            return self._capture(query)
        finally:
            self._capturing = False

    def _capture(self, query):
        self.stage_inputs(query)
        hot = {}
        for stage in ("prefix", "D2", "D1"):
            self._hot_candidates = {}
            try:
                if stage == "prefix":
                    self._prefix()
                else:
                    output = self._action(stage)
                    if stage == "D2":
                        self.register_buffer("_action_output", torch.empty_like(output), persistent=False)
                    del output
                hot[stage] = max(self._hot_candidates.values(), key=lambda t: t.nbytes)
            finally:
                self._hot_candidates = None
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        for stage in ("prefix", "D2", "D1"):
            def run(stage=stage):
                if stage == "prefix":
                    self._prefix()
                else:
                    self._action_output.copy_(self._action(stage))

            self._recording = []
            self._dispatch = Counter()
            fork_join = stage == "prefix" and self.tuning.get("dual_stream_vision_dino_siglip", False)
            node_l2 = self.tuning.get("action_l2_bytes", 0) if stage != "prefix" else 0
            l2_bytes = node_l2 or self.config["hardware"]["l2_cache_bytes"]
            if stage == "prefix" and self.tuning.get("activation_l2_prefix"):
                node_l2 = l2_bytes = 24 << 20
            elif stage == "prefix":
                l2_bytes = self.tuning.get("prefix_l2_bytes", l2_bytes)
            graph = FlatGraphRunner(device=self.device, arena=self.arena,
                                    persistent_l2_bytes=l2_bytes,
                                    allow_fork_join=fork_join, per_node_l2=bool(node_l2))
            try:
                graph.capture(GraphStage(run, None if node_l2 or fork_join else hot[stage]))
                self._graph_slots[stage] = tuple(self._recording)
                self.graph_dispatch[stage] = [
                    dict(projection=name, shape=shape, engine=engine, cta_group=group,
                         profiled=profiled, calls=count)
                    for (name, shape, engine, group, profiled), count in self._dispatch.items()
                ]
            finally:
                self._recording = None
                self._dispatch = None
            self.graphs[stage] = graph
        self.reset_sequence()
        if self.vlm_depth is not None:
            self.vlm_depth.register_dynamic_buffers(self)
        self._seal_inventory()
        return self.graphs

    def release_graphs(self):
        """Retire captured graphs before recalibration or unloading this checkpoint."""
        if self.graphs:
            torch.cuda.synchronize(self.device)
            self.graphs.clear()
        self.graph_dispatch.clear()
        self._graph_slots.clear()
        self.reset_sequence()

    @torch.inference_mode()
    def force_all_routes(self, bits=None):
        if bits is not None and bits not in (2, 4, 6, 8):
            raise ValueError("expected W2, W4, W6, W8 or None")
        if self.router is None:
            self._warm_force.fill_(8 if bits is None else bits)
        else:
            self.router.force_all(bits)

    def collect_route_histogram(self):
        route_bits = self.router.route_bits.cpu().numpy()
        if self.router.depth_floor_checks and self._last_slots:
            executed = set(self._last_slots)
            for name, floor in self.router.depth_floor_checks.items():
                slot = self.router.slots[name]
                if slot in executed and route_bits[slot] < floor:
                    raise RuntimeError(f"VLM precision floor W{floor} violated by {name}")
        values = route_bits[list(self._last_slots)].astype(int)
        counts = {f"W{b}": int((values == b).sum()) for b in (2, 4, 6, 8)}
        if sum(counts.values()) != values.size:
            raise RuntimeError("a routed projection recorded an unsupported precision")
        return counts

    def reset_sequence(self):
        self.reuse.start_sequence(object())
        self._last_chunk = None
        self._last_slots = ()

    def postprocess(self, cpu_numpy, query):
        return cpu_numpy

    @torch.inference_mode()
    def run_query(self, query, mode="D2"):
        if mode not in ("D1", "D2", "D1-CL") or not self.graphs:
            raise ValueError("run_query requires captured graphs and a supported mode")
        start = time.perf_counter_ns()
        stage = "D2" if mode == "D2" else "D1"
        decode = getattr(query, "decode_actions", True)
        closed = mode == "D1-CL" and decode
        sequence = (query.repetition, query.sequence)
        if stage == "D2" or query.sequence_start:
            self.reset_sequence()
        self._last_slots = ()
        self.reuse.start_sequence(sequence)
        boundary = self.reuse.action
        repeat = boundary.reused_action() if closed else None
        if repeat is not None:
            # The prior plan is still the available action chunk. The environment
            # executes just its first vector again, exactly once at this boundary.
            boundary.record(repeat, repeated=True)
            plan = self._last_chunk.copy()
            plan[0] = repeat
            return QueryResult(plan, (time.perf_counter_ns()-start)/1e6, 0., 0., True, repeat)
        stage_start = time.perf_counter_ns()
        self.stage_inputs(query)
        stage_ms = (time.perf_counter_ns() - stage_start) / 1e6
        e0, e1, e2 = self._events
        live = self._live_routing
        slots = []

        def prefix():
            if live:
                self._prefix()
            else:
                self.graphs["prefix"].replay()
                slots.extend(self._graph_slots["prefix"])

        self._recording = slots if live else None
        try:
            e0.record()
            self.reuse.begin_query(sequence, query.id, query.instruction, prefix)
            e1.record()
            if live:
                output = self._action(stage)
            else:
                self.graphs[stage].replay()
                slots.extend(self._graph_slots[stage])
                output = self._action_output
            e2.record()
        finally:
            self._recording = None
        # Cast on CPU to avoid a device allocation at the output boundary.
        raw = output.cpu().float().numpy()
        post_start = time.perf_counter_ns()
        acts = np.asarray(self.postprocess(raw, query)) if decode else raw[None]
        post_ms = (time.perf_counter_ns() - post_start) / 1e6
        if not np.isfinite(acts).all() or (decode and (acts.ndim != 2 or acts.shape[-1] != 7)):
            raise ValueError(f"invalid action chunk {acts.shape}")
        if closed:
            boundary.record(acts[0])
            self._last_chunk = acts.copy()
        elapsed = (time.perf_counter_ns()-start) / 1e6
        self._last_slots = tuple(slots)
        return QueryResult(acts, elapsed, e0.elapsed_time(e1), e1.elapsed_time(e2), False, acts[0], stage_ms, post_ms)
