"""Live CogACT vision/DiT QG128 routing with source-qualified GPU reuse."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np
import torch

from cogact_sbq import CHUNK_STEPS, OBSERVATION_LIMIT, STATE_LIMIT, STEPS, PairedCogACTPipeline
from cogact_base import CogACTSession
from slice_dit import install_policy_stages
from hybrid_banks import install_non_language
from hybrid_checkpoint import load_checkpoint
from language_fp8 import FixedLanguageFP8, is_fixed_language_group
from qmq_bindings import extension
from qg128_native_port import NativePort
from qg128_port_graph import RoutedCapture, WIDTHS, allocate, copy_tensors


VISION = 51
DENOISE = 10
SLOTS = VISION + DENOISE
VISION_NAME = re.compile(r"vlm\.vision_backbone\.(dino|siglip)_featurizer\.blocks\.\d+")


def digest(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


@dataclass(frozen=True)
class ResidualSource:
    residual: torch.Tensor
    rep: int
    sequence: str
    query: int
    step: int
    bits: int


class ReuseSession:
    """Apply the archived pixel/state gate and retain only fresh same-sequence data."""

    def __init__(self, arm):
        if arm not in ("D1", "D2"):
            raise ValueError(f"Unknown reuse arm {arm}")
        self.arm = arm
        self.enabled = arm == "D1"
        self.last = None
        self.cache = {}

    def prepare(self, request, rep):
        meta, _, image, state, _ = request
        identity = (rep, meta["sequence"], meta["query"], meta["instruction"], meta["frame"])
        prior = (rep, meta["sequence"], meta["query"] - 1, meta["instruction"], meta["frame"] - meta["stride"])
        reset = bool(meta["sequence_start"]) or self.last is None or self.last[0] != prior
        if reset:
            self.cache.clear()
            self.last = None
        if not self.enabled:
            return (identity, None, None), {}, None, reset
        miniature = np.asarray(image)[::12, ::16, :3].astype(np.float32) / 255.0
        state = np.asarray(state).copy()
        distances = None
        if not reset:
            _, previous_image, previous_state = self.last
            distances = [float(np.abs(miniature - previous_image).mean()), float(np.abs(state - previous_state).max())]
        eligible = distances is not None and distances[0] <= OBSERVATION_LIMIT and distances[1] <= STATE_LIMIT
        sources = self.cache.copy() if eligible else {}
        for step, source in sources.items():
            if (source.rep, source.sequence, source.query, source.step) != (rep, meta["sequence"], meta["query"] - 1, step):
                raise ValueError("Cross-query residual source does not match the actual predecessor")
        return (identity, miniature, state), sources, distances, reset

    def commit(self, current, fresh, residuals):
        self.last = current
        rep, sequence, query, _, _ = current[0]
        self.cache = {
            step: ResidualSource(residuals[step].clone(), rep, sequence, query, step, bits)
            for step, bits in enumerate(fresh[:CHUNK_STEPS]) if self.enabled and bits in WIDTHS
        }


class HybridCapture(RoutedCapture):
    def __init__(self, port, stream):
        super().__init__(port, stream, audit=True)
        if self.dispatch != "preferred" or self.partitions or not self.conditional:
            raise ValueError("Hybrid action capture requires the original single-graph preferred vision dispatch")
        self.hybrid_graph = extension("_qmq_rtx_hybrid_graph", "rtx_hybrid_graph.cpp",
                                      (str(self.api.library),))
        self.reuse_enabled = torch.zeros(1, dtype=torch.int32, device="cuda")
        self.incoming_widths = torch.full((DENOISE,), -1, dtype=torch.int32, device="cuda")
        self.fresh_widths = torch.full_like(self.incoming_widths, -1)
        self.route_kinds = torch.full_like(self.incoming_widths, -1)
        self.incoming = None
        self.residuals = None

    def action(self, step, hidden, default, fresh):
        if self.incoming is None:
            self.incoming = torch.empty((DENOISE, *hidden.shape), dtype=hidden.dtype, device=hidden.device)
            self.residuals = torch.empty_like(self.incoming)
        slot = self.slot(f"denoise.{step}", default)
        if slot != VISION + step:
            raise ValueError("The physical action router slots do not follow all 51 vision blocks")
        values = hidden.to(torch.bfloat16).contiguous()
        self.stop_parent()
        children = self.hybrid_graph.split(
            self.handle, values.data_ptr(), values.numel(), self.weights.data_ptr(),
            self.scale.data_ptr(), self.bias.data_ptr(), slot, step, self.desired.data_ptr(),
            self.features.data_ptr(), self.forced.data_ptr() + slot * 4, self.reuse_enabled.data_ptr(),
            self.incoming_widths.data_ptr(), self.fresh_widths.data_ptr(),
        )

        output = allocate(hidden)
        for branch, child in enumerate(children):
            self.api("ir_branch_start", self.raw, child)
            try:
                if branch < len(WIDTHS):
                    bits = WIDTHS[branch]
                    with self.override(None if bits == default else bits):
                        value = fresh()
                    self.residuals[step].copy_(value - hidden)
                    kind = 0
                elif branch == 4 and step > 0:
                    value = hidden + self.residuals[step - 1]
                    bits, kind = -1, 1
                else:
                    # The adjacent body at step zero cannot be selected. Keep
                    # a valid body for CUDA Graph instantiation and audit it.
                    value = hidden + self.incoming[step]
                    bits, kind = -1, 2 if branch == 5 else 1
                copy_tensors(output, value)
                status = self.hybrid_graph.ir_hybrid_receipt(
                    self.desired.data_ptr(), self.executed.data_ptr(), self.fresh_widths.data_ptr(),
                    self.route_kinds.data_ptr(), slot, step, bits, kind, self.raw,
                )
                if status:
                    raise RuntimeError(f"Hybrid action receipt failed: {self.api.native.cuda_error(status)}")
            finally:
                self.api("ir_branch_stop", self.raw)
            self.branches.append(dict(slot=f"denoise.{step}", bits=bits if bits > 0 else None,
                                      execution=("compute", "step", "chunk")[kind]))
        self.start_parent()
        return output

    def stage_reuse(self, enabled, sources):
        self.reuse_enabled.fill_(int(enabled))
        self.incoming_widths.fill_(-1)
        self.fresh_widths.fill_(-1)
        self.route_kinds.fill_(-1)
        self.desired.fill_(-1)
        self.executed.fill_(-1)
        for step, source in sources.items():
            self.incoming_widths[step] = source.bits
            self.incoming[step].copy_(source.residual)

    def receipt(self, sources, enabled, meta, rep):
        route = self.check(locked=False)
        natural = route["selected"]
        if len(natural) != SLOTS or tuple(route["labels"][-DENOISE:]) != tuple(f"denoise.{i}" for i in range(DENOISE)):
            raise ValueError("Incomplete hybrid device router receipt")
        action = natural[-DENOISE:]
        kinds, fresh = torch.stack((self.route_kinds, self.fresh_widths)).cpu().tolist()
        results = []
        for step, (bits, kind, actual_fresh) in enumerate(zip(action, kinds, fresh, strict=True)):
            previous = sources.get(step)
            cross = enabled and previous is not None and previous.bits == bits
            adjacent = enabled and step > 0 and fresh[step - 1] == bits
            expected = 2 if cross else 1 if adjacent else 0
            if kind != expected or actual_fresh != (bits if kind == 0 else -1):
                raise ValueError(("GPU reuse selector or compute receipt differs", step, bits, kind, expected, actual_fresh))
            row = dict(step=step, bits=bits, route=("compute", "step", "chunk")[kind],
                       executed_blocks=12 if kind == 0 else 0)
            if kind == 1:
                row.update(source_step=step - 1, source_query=meta["query"], source_sequence=meta["sequence"],
                           source_rep=rep, source_bits=fresh[step - 1])
            if kind == 2:
                row.update(source_step=previous.step, source_query=previous.query, source_sequence=previous.sequence,
                           source_rep=previous.rep, source_bits=previous.bits)
            results.append(row)
        return route, action, results, fresh


class HybridRuntime(PairedCogACTPipeline):
    def __init__(self, core, state, port, language, checkpoint):
        self.language = language
        self.checkpoint = checkpoint
        super().__init__(core, state, port)
        self.cuts_by_label = {name: cut for name, cut in self.cuts_by_label.items() if not is_fixed_language_group(name)}
        if len(self.cuts_by_label) != SLOTS:
            raise ValueError("The archived calibration must supply exactly 51 vision and 10 action values")

    def install_router(self):
        labels = []
        for name, module in self.core.named_modules():
            if VISION_NAME.fullmatch(name) is None:
                continue
            default = self.port.hybrid_vision_defaults[name]
            origin = module.forward

            def routed(x, *args, _name=name, _default=default, _origin=origin, **kwargs):
                if self.routing is None:
                    return _origin(x, *args, **kwargs)
                return self.routing.split(_name, x, _default, lambda: _origin(x, *args, **kwargs))

            module.forward = routed
            labels.append(name)
        if len(labels) != VISION or set(labels) != set(self.port.hybrid_vision_defaults):
            raise ValueError("Expected the original 24 DINO and 27 SigLIP groups")

    def resident(self, names, pixels, tokens, noise):
        self.state.current = -1
        self.port.weight_action = False
        z = self.condition(names, pixels, tokens).to(dtype=self.net.positional_embedding.dtype)
        self.port.enter_weight_action()
        conditions = torch.cat((z, self.net.z_embedder.uncondition.unsqueeze(0)))
        cond_by_width = {}
        x = noise
        for step, (t, ra, rb, ca, cb) in enumerate(self.steps):
            self.state.current = step
            default = self.depths[step]
            if default not in cond_by_width:
                cond_by_width[default] = self.net.z_embedder(conditions, False)
            xa = self.net.x_embedder(torch.cat((x, x)))
            hidden = torch.cat((t + cond_by_width[default], xa), dim=1) + self.net.positional_embedding
            hidden = self.routing.action(step, hidden, default, lambda: self.blocks(hidden)) if self.routing else self.blocks(hidden)
            eps = self.net.final_layer(hidden)[:, 1:, :7]
            guided = eps[1:] + 1.5 * (eps[:1] - eps[1:])
            x0 = ra * x - rb * guided
            x = x0 * ca + cb * ((ra * x - x0) / rb)
        return x

    def capture(self, key, names, values, outer):
        stream = torch.cuda.Stream()
        stream.wait_stream(outer)
        with torch.cuda.stream(stream):
            static = tuple(value.clone() for value in values)
            graph = HybridCapture(self.port, stream)
            run = lambda: self.resident(names, static[:-2], static[-2], static[-1])
            with self.language.installed(expected_rows=int(static[-2].shape[1]) + 256):
                try:
                    for width in (*WIDTHS, None):
                        self.port.active_width = width
                        run()
                finally:
                    self.port.active_width = None
                self.routing = graph
                self.fused_capture_blocks = []
                try:
                    output = graph.capture(run)
                    if tuple(graph.labels) != tuple(self.cuts_by_label):
                        raise ValueError(("Exact-v8 retained label order changed", graph.labels))
                    expected = [(step if width == default else STEPS.index(width), block)
                                for step, default in enumerate(STEPS) for width in WIDTHS for block in range(12)]
                    if self.fused_capture_blocks != expected:
                        raise ValueError("Each actual compute branch must capture all twelve exact-v8 DiT blocks")
                    graph.language_proof = self.language.proof()
                    graph.captured_dit_blocks = len(self.fused_capture_blocks)
                    graph.calibrate([self.cuts_by_label[label] for label in graph.labels])
                    graph.pin(False)
                finally:
                    self.routing = None
                    self.fused_capture_blocks = None
        outer.wait_stream(stream)
        self.entries[key] = graph, static, output
        self.graph_stats["captures"] += 1
        return graph, static, output

    def new_session(self, arm="D2"):
        return ReuseSession(arm)

    def metadata(self):
        return dict(self.setup, warmed_fp8_shapes=[list(shape) for shape in sorted(self.port.fp8_shapes)],
                    graph_shapes=[dict(native_rows=graph.language_proof["token_rows"],
                                       graph_nodes=graph.nodes, captured_dit_blocks=graph.captured_dit_blocks)
                                  for graph, _, _ in self.entries.values()])

    @torch.inference_mode()
    def query(self, request, rep, controller, observed_noise=None, unnorm_key=None):
        meta, image, _, _, source_noise = request
        if tuple(source_noise.shape) != (1, 16, 7) or source_noise.dtype != torch.float32:
            raise ValueError("Expected frozen CogACT FP32 source noise [1,16,7]")
        current, sources, distances, reset = controller.prepare(request, rep)
        names, pixels, tokens = self.prepare(image, meta["instruction"])
        noise = source_noise.to(tokens.device)
        values = (*pixels, tokens, noise)
        outer = torch.cuda.current_stream()
        shape = tuple((tuple(value.shape), value.dtype, value.device) for value in values)
        key = names, shape, outer.cuda_stream
        captured = key not in self.entries
        graph, static, output = self.capture(key, names, values, outer) if captured else self.entries[key]
        for dst, src in zip(static, values, strict=True):
            dst.copy_(src)
        graph.stage_reuse(controller.enabled, sources)
        self.language.markers.fill_(-1)
        graph.replay()
        self.graph_stats["replays"] += 1
        proof, bits, events, fresh = graph.receipt(sources, controller.enabled, meta, rep)
        if tuple(output.shape) != (1, 16, 7):
            raise ValueError(f"Unexpected CogACT action shape {tuple(output.shape)}")
        raw = output[0].float().cpu().numpy()
        if not np.isfinite(raw).all():
            raise ValueError("Hybrid GPU Graph generated nonfinite controls")
        controller.commit(current, fresh, graph.residuals)
        normal = raw.clip(-1, 1)
        normal[:, 6] = np.where(normal[:, 6] < 0.5, 0, 1)
        stats = self.core.get_action_stats(unnorm_key or self.checkpoint["unnorm_key"])
        low, high = (np.asarray(stats[k]) for k in ("q01", "q99"))
        action = np.where(stats.get("mask", np.ones_like(low, dtype=bool)), 0.5 * (normal + 1) * (high - low) + low, normal)
        if observed_noise is not None:
            staged = static[-1].detach().cpu().numpy()
            if not np.array_equal(staged, source_noise.numpy()):
                raise ValueError("CUDA Graph noise differs from the frozen source")
            observed_noise.update(actual_noise_sha256=digest(staged), noise_shape=list(staged.shape),
                                  noise_dtype=str(noise.dtype), token_ids_sha256=digest(tokens.cpu().numpy()),
                                  pixel_input_shapes=[list(value.shape) for value in pixels])
        receipts = proof["selected"]
        natural = graph.desired[:SLOTS].cpu().tolist()
        language_markers = self.language.markers.cpu().tolist()
        if language_markers != [256 + int(tokens.shape[1])] * 2 or natural != receipts:
            raise ValueError("Live CUDA scorer or full-length fixed language markers disagree")
        physical = receipts[:VISION] + [row["bits"] if row["route"] == "compute" else None for row in events]
        return action, dict(router_labels=proof["labels"], natural_widths=natural, actual_widths=receipts,
                            physical_compute_widths=physical, bits=bits, events=events, routes=[e["route"] for e in events],
                            fixed_llama_layer_slots=32, visual_tokens=256, text_tokens=int(tokens.shape[1]),
                            full_language_rows=language_markers[0], language_prefill=graph.language_proof,
                            captured_dit_blocks_per_graph=graph.captured_dit_blocks,
                            graph_replays=1, graph_captured=captured, graph_nodes=graph.nodes, cache_reset=reset,
                            chunk_distance=distances, gpu_scorer_feature_rms=proof["feature_rms"],
                            step_hits=sum(row["route"] == "step" for row in events),
                            chunk_hits=sum(row["route"] == "chunk" for row in events),
                            computed_steps=[row["step"] for row in events if row["route"] == "compute"],
                            raw_normalized_gripper=raw[:, 6].tolist(), output_shape=[16, 7], internal_action_shape=[1, 16, 7],
                            action_slots=list(range(16)), output_sha256=digest(action))


@torch.inference_mode()
def build_runtime(run, out, model="installed-base", bank_manifest=None):
    run, out = Path(run), Path(out)
    core, metadata, checkpoint_banks = load_checkpoint(model, run, out)
    manifest = Path(checkpoint_banks if bank_manifest is None else bank_manifest)
    if manifest.read_bytes() != Path(checkpoint_banks).read_bytes():
        raise ValueError("The requested bank manifest differs from the one verified against this checkpoint")
    state = SimpleNamespace(current=-1)
    port = NativePort()
    if not all((port.routed, port.fused, port.hybrid_action, port.action_chain, port.fp8_trials == 20)) or port.prefetch or port.device_depth:
        raise ValueError("Hybrid engine requires exact-v8 native fused QG128 and shared eager FP8 tuning")
    installed = install_non_language(core, state, port, json.loads(manifest.read_bytes()))
    projector = [row for row in installed if row["members"][0].startswith("vlm.projector.")]
    if len(projector) != 3 or any(row["default_bits"] != 8 for row in projector):
        raise ValueError("The three original fixed W8 CogACT projector banks changed")
    stages = install_policy_stages(core, "cogact")
    language = FixedLanguageFP8(core, checkpoint_sha256=metadata["checkpoint_sha256"])
    runtime = HybridRuntime(core, state, port, language, metadata)
    setup = dict(checkpoint=metadata, language=language.metadata(), source_manifest=str(manifest),
                 source_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(), bank_receipts=installed,
                 stages=stages, source_calibration="exact-v8 Base recorded cuts, reused for both checkpoint modes",
                 live_vision_slots=VISION, live_action_slots=DENOISE, routed_language_slots=0,
                 action_compute_blocks=12, cross_query_retained_step_range=list(range(CHUNK_STEPS)),
                 action_boundary_schedule=list(STEPS),
                 action_boundary_precision="Original time, x/z ingress and final projection use the step schedule. The 10 live slots select the complete 12-block trunk at each step.",
                 fixed_projector_banks=[row["members"] for row in projector], fixed_projector_bits=8,
                 observation_limit=OBSERVATION_LIMIT, state_limit=STATE_LIMIT)
    runtime.setup = setup
    (out / "hybrid-installation.json").write_text(json.dumps(setup, indent=2, allow_nan=False) + "\n")
    return runtime


def load_session(spec):
    arm = spec.get("arm", "D2")
    if arm not in ("D1", "D2"):
        raise ValueError("CogACT-LIBERO hybrid session requires D1 or D2")
    from libero_policy import validate_session_checkpoint

    validate_session_checkpoint(spec["checkpoint"])
    runtime = build_runtime(spec["run"], Path(spec["work_dir"]) / "cogact-libero", model="libero")
    return CogACTSession(runtime, lambda: runtime.new_session(arm), "agentview_image", libero=True)
