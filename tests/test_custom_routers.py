"""Custom router contracts at the CPU boundary and in real Thor CUDA graphs."""

import ctypes
from dataclasses import FrozenInstanceError, replace
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from emboquant import (CallableRouter, FixedBitRouter, PrecisionRouter, QueryRecord, QueryRouter,
                       RMSCrestRouter, RouterContext, ScheduleRouter, SliceLayerConfig, build_router)
from emboquant import cli
from emboquant.assets import Assets
from emboquant.graph_runtime import FlatGraphRunner
from emboquant.measurement import NVMLSampler, _CTypesNVML, _ProcessInfo
from emboquant.models import base_adapter
from emboquant.models.base_adapter import EmboQuantModelAdapter
from emboquant.producer import prepare_producer, produce_into
from emboquant.residual_slice import FusedGateUpSliceLinear, ResidualSliceLinear
from emboquant.sdk import _adapter_config, _matching_environment
from emboquant.presets import resolve
from emboquant.slice_bank import pack_weight, pack_weights
from emboquant.tuner import KernelChoice, ShapeKernelTuner
from emboquant.worker import WorkerSession, _METHODS, _pack_router
from test_hadamard_rotation import ref_block_fwht


THOR = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires Thor CUDA producers")
KEYS = ("None/vision.layers.0.proj/0", "0/expert.layers.1.proj/0", "1/expert.layers.2.proj/0")


class ImportableRouter(QueryRouter):
    def __init__(self, bits=4):
        super().__init__(on_prefix=lambda _: bits)


class HighThresholds(PrecisionRouter):
    def thresholds(self, slot):
        return (20., 30., 40.)


def slots_for(device="cpu", *, anchors=True):
    from emboquant.router import RouteSlots

    return RouteSlots(KEYS, torch.ones((3, 8, 2)), device, anchors)


def test_slot_metadata_and_signed_mapping():
    slots = slots_for()
    slots.activate(QueryRouter(base_policy={"type": "rms_crest", "anchor_step_min_bits": 4,
                                          "slot_min_bits": {"vision.*": 6}}))
    assert slots.slot_names == KEYS and (slots.slot_count, slots.entry_count) == (3, 6)
    assert slots.keys == ((None, "vision.layers.0.proj"), (0, "expert.layers.1.proj"), (1, "expert.layers.2.proj"))
    assert slots.families[-2:] == ("expert.layers.*.proj",) * 2
    assert slots.step_indices[None] == (0, 3)
    assert slots.family_indices["expert.layers.*.proj"] == (1, 2, 4, 5)
    assert slots.indices_for("expert.*", step=1) == (2, 5)
    assert slots.indices_for("expert.*", anchor=True) == (4, 5)
    assert slots.indices_for(KEYS[2], anchor=False) == (2,)
    assert slots.device.type == "cpu"
    assert slots.min_bits_tensor.tolist() == [6, 2, 2, 6, 4, 4]
    with pytest.raises(TypeError):
        slots.family_indices["other"] = ()
    pointers = slots.forced_bits.data_ptr(), slots.thresholds.data_ptr()
    slots.apply_decision({"forced_bits": torch.tensor([2, -2, 0]), "thresholds": [1., 2., 3.],
                          "crest_weight": torch.tensor([.3])})
    assert slots.forced_bits.tolist() == [6, -2, 0, 6, -4, -4]
    assert slots.thresholds.tolist() == [[1., 2., 3.]] * 6
    assert slots.crest_weight.item() == pytest.approx(.3)
    slots.apply_decision({"bits": "w8", "family_bits": {"expert.layers.*.proj": "-w4"},
                          "step_bits": {"1": {"expert.*": 6}}})
    assert slots.forced_bits.tolist() == [8, -4, 6, 8, -4, 6]
    # The second partial update does not carry the first query's overrides.
    slots.apply_decision({"vision.*": 8})
    assert slots.forced_bits.tolist() == [8, 0, 0, 8, -4, -4]
    slots.apply_decision({"slot_bits": {"expert.*": 6}, "incremental": True})
    assert slots.forced_bits.tolist() == [8, 6, 6, 8, 6, 6]
    slots.forced_bits.fill_(2)
    slots.apply_decision(None)
    assert slots.forced_bits.tolist() == [6, 2, 2, 6, 4, 4]
    slots.apply_forced_bits(torch.tensor(-2), enforce_min_bits=False)
    assert slots.forced_bits.tolist() == [-2] * 6
    assert pointers == (slots.forced_bits.data_ptr(), slots.thresholds.data_ptr())
    with pytest.raises(ValueError, match="activation_space"):
        slots.activate(CallableRouter(lambda slot, x: 4, activation_space="other"))


def test_binding_and_calibrated_base():
    seen = []

    class Bound(PrecisionRouter):
        def bind(self, slots, *, model, device):
            seen.append((slots, model, device))

        def route_action(self, context):
            return 4

    slots = slots_for()
    slots.components[:, :, 0] = 9
    calibrated = RMSCrestRouter(crest_weight=.5)
    slots.activate(QueryRouter(base_policy=calibrated), model="smolvla")
    assert slots.thresholds.tolist() == [[9.5] * 3] * 6
    assert slots.prefix_hook is slots.action_hook is None
    module = torch.nn.Linear(8, 3)
    query = QueryRouter(module, feature_fn=lambda ctx: torch.as_tensor(ctx.state))
    slots.activate(query)
    assert not module.training and slots.prefix_hook is not None
    bound = Bound()
    # A boundary hook can also be installed directly on the instance.
    bound.route_action = lambda _: 6
    slots.activate(bound, model="smolvla", calibrated_base=calibrated)
    assert seen == [(slots, "smolvla", slots.device)]
    assert slots.action_hook(None) == 6 and slots.prefix_hook is None
    assert slots.thresholds.tolist() == [[9.5] * 3] * 6
    assert not CallableRouter(lambda *a: 2).enforce_min_bits
    assert CallableRouter(lambda *a: 2, graph_capturable=True).enforce_min_bits


@pytest.mark.parametrize("spec", [f"{__name__}:ImportableRouter", {"type": f"{__name__}:ImportableRouter", "bits": 6}])
def test_cli_and_worker_importable_router_specs(tmp_path, monkeypatch, spec):
    assert isinstance(build_router(spec), ImportableRouter)
    other_environment = "only_on_worker:Router"
    assert _pack_router(other_environment) == other_environment
    assert _pack_router({"type": other_environment, "schedule": "worker-only.json"}) == {
        "type": other_environment, "schedule": "worker-only.json"}
    assert _pack_router(spec) == spec
    calls = []
    worker = WorkerSession.__new__(WorkerSession)
    worker._call = lambda *a: calls.append(a)
    worker.set_router(spec)
    worker.set_router_context({"difficulty": .2})
    assert "set_router_context" in _METHODS
    assert calls == [("set_router", spec), ("set_router_context", {"difficulty": .2})]
    manifest, checkpoint = tmp_path / "manifest.json", tmp_path / "checkpoint"
    manifest.touch()
    checkpoint.mkdir()
    profile = tmp_path / "thor.json"
    profile.write_text(json.dumps({"models": {"smolvla": {
        "request_manifest": str(manifest), "checkpoint": str(checkpoint),
    }}}))
    monkeypatch.setenv("EMBOQUANT_ASSETS", str(profile))
    output = tmp_path / "output"
    router = spec if isinstance(spec, str) else json.dumps(spec)
    assert cli.main(["run", "thor", "smovla", "--stage-only", "--output", str(output), "--router", router]) == 0
    assert json.loads((output / "status.json").read_text())["mode"] == "D2"
    config = _adapter_config(resolve("smovla"), Assets.load(profile, "smovla"), None,
                             {"router": {"type": f"{__name__}:ImportableRouter", "bits": 6}}, None)
    assert config["router"]["bits"] == 6 and config["_router_calibration_base"]["type"] == "rms_crest"
    assert isinstance(build_router(config["router"]), ImportableRouter)


def test_configured_python_is_not_matched_by_a_shared_symlink(tmp_path, monkeypatch):
    monkeypatch.delenv("EMBOQUANT_IN_PROCESS", raising=False)
    python = tmp_path / "python"
    python.touch()
    local, worker = tmp_path / "local", tmp_path / "worker"
    for root in (local, worker):
        (root / "bin").mkdir(parents=True)
        (root / "bin/python").hardlink_to(python)
    monkeypatch.setattr(sys, "executable", str(local / "bin/python"))
    preset = resolve("smovla", mode="A")
    profile = Assets(None, {"python": str(worker / "bin/python")}, model="smolvla")
    assert not _matching_environment(profile, preset)
    monkeypatch.setenv("EMBOQUANT_MODEL", "smolvla")
    monkeypatch.setenv("EMBOQUANT_IN_PROCESS", "1")
    assert _matching_environment(profile, preset)


def test_native_smolvla_uses_selected_interpreter(tmp_path, monkeypatch):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (tmp_path / "requests").touch()
    profile = tmp_path / "thor.json"
    profile.write_text(json.dumps({"models": {"smolvla": {
        "python": str(tmp_path / "worker/bin/python"), "checkpoint": "checkpoint", "request_manifest": "requests",
    }}}))
    monkeypatch.delenv("EMBOQUANT_IN_PROCESS", raising=False)
    calls = []
    monkeypatch.setattr(cli, "_launch_run", lambda *args: calls.append(args) or 0)
    assert cli.main(["run", "thor", "smolvla", "A", "--assets", str(profile),
                     "--output", str(tmp_path / "out")]) == 0
    selected, preset, output, _, _, manifest, _ = calls[0]
    assert selected.path("python") == tmp_path / "worker/bin/python"
    assert preset.name == "A" and output == tmp_path / "out" and manifest == tmp_path / "requests"


def make_query(i, *, start=False, tag=None, source=None):
    return QueryRecord(str(i if tag is None else tag), 0, i, start, i, "pick up", None, None, None, None,
                       np.full(8, i, dtype=np.float32), np.zeros((1, 50, 32), dtype=np.float32),
                       source or {})


@pytest.fixture
def tiny_adapter(monkeypatch):
    """Keep the real adapter/producer/graph path, with no external checkpoint."""
    class Tiny(EmboQuantModelAdapter):
        model_name = "smolvla"
        reuse_shape = (1, 50, 720, 10)
        current_query_layout = 0

        def setup(self):
            self.register_buffer("inputs", torch.ones((50, 720), dtype=torch.bfloat16, device=self.device))
            self.tuner = ShapeKernelTuner(fallback=KernelChoice("quad"))

        def query_layout(self, query):
            return 0

        def stage_inputs(self, query):
            self.inputs.fill_(float(query.state[0]))

        def vision_language(self):
            return self.project("vision", self.inputs)

        def action(self, mode):
            self.step = 0
            return self.project("action", self.inputs, anchor=mode != "D2")[:2, :7]

    w = torch.eye(128, 720, dtype=torch.bfloat16)
    linear = ResidualSliceLinear(pack_weight(w))
    monkeypatch.setattr(base_adapter, "AdapterWeights", lambda *a, **k: torch.nn.ModuleDict(
        {"vision": linear, "action": linear}))
    config = {
        "extends": "base_thor.json", "models": {"smolvla": {"checkpoint": "unused"}},
        "router": {"anchor_step_min_bits": 2},
        "tuning": {"persistent_row_producer": True, "skip_forced_route_scores": True},
    }
    adapter = Tiny(config)
    queries = [make_query(i, start=i == 0) for i in range(8)]
    adapter.calibrate(queries)
    adapter.capture(queries[0])
    try:
        yield adapter
    finally:
        adapter.release_graphs()


@THOR
@pytest.mark.parametrize("side_stream", [False, True])
def test_query_router_switches_signed_codes_without_recapture(tiny_adapter, monkeypatch, side_stream):
    adapter = tiny_adapter
    graphs = tuple(adapter.graphs.values())
    adapter.set_router("w4")
    adapter.set_router(ScheduleRouter(bits=6))
    adapter.set_router(RMSCrestRouter())
    assert tuple(adapter.graphs.values()) == graphs and adapter.capture_count == 1
    calls = []

    class Module(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("codes", torch.tensor([2, 4, 6, 8, -4, -6, 0], dtype=torch.int32))

        def forward(self, ctx):
            calls.append((ctx, torch.cuda.current_stream()))
            return self.codes[ctx.query.frame % len(self.codes)].expand(ctx.slots.slot_count)

    module = Module()
    router = QueryRouter(module, on_action=lambda ctx: calls.append((ctx, torch.cuda.current_stream())),
                         base_policy=HighThresholds(), use_stream=side_stream)
    adapter.set_router(router)
    assert not module.training and module.codes.is_cuda
    assert tuple(adapter.graphs.values()) == graphs and adapter.capture_count == 1
    adapter.set_router_context({"common": 1, "conflict": "session"})
    for i, width in enumerate((2, 4, 6, 8, 4, 6, 2)):
        query = make_query(i, start=i == 0, source={"router_context": {"conflict": "source", "record": i}})
        result = adapter.run_query(query, "D1", router_context={"aux": 2, "conflict": "aux"})
        prefix, action = calls[-2][0], calls[-1][0]
        assert prefix.stage == "prefix" and action.stage == "action" and not action.prefix_reused
        assert prefix.model == "smolvla" and prefix.query is query and prefix.state is query.state
        assert prefix.extra == {"common": 1, "aux": 2, "conflict": "source", "record": i}
        assert len(prefix.action_history) == i
        if i:
            np.testing.assert_array_equal(prefix.prev_action, previous.executed_action)
            np.testing.assert_array_equal(prefix.prev_chunk, previous.actions)
        assert adapter.last_graph_replayed and adapter.collect_route_histogram()[f"W{width}"] == 2
        previous = result
    assert calls[0][1] == (router._stream if side_stream else torch.cuda.current_stream())
    with pytest.raises(FrozenInstanceError):
        prefix.stage = "action"
    adapter.run_query(make_query(7, tag=6), "D1")
    assert calls[-1][0].prefix_reused and sum(adapter.collect_route_histogram().values()) == 1
    slots = adapter.router
    values = torch.tensor([4, -2], device=adapter.device)
    with monkeypatch.context() as patch:
        def sync(*a, **k):
            raise AssertionError("router attempted to read a CUDA tensor on the host")
        for name in ("item", "cpu", "tolist", "__bool__", "__int__"):
            patch.setattr(torch.Tensor, name, sync)
        slots.apply_forced_bits(values)
        slots.apply_forced_bits(values.repeat(2))
        slots.apply_forced_bits(values[0])
    assert slots.forced_bits.tolist() == [4] * slots.entry_count


@THOR
def test_context_history_after_d2_and_closed_loop_repeats(tiny_adapter):
    adapter = tiny_adapter
    calls = []

    class Policy(QueryRouter):
        resets = 0

        def reset_episode(self):
            self.resets += 1

    router = Policy(on_action=lambda ctx: calls.append(ctx) or 4)
    adapter.set_router(router)
    for frame in range(11):
        adapter.run_query(make_query(frame + 1, start=frame == 0), "D2")
        assert len(calls[-1].action_history) == min(frame, 8)
    adapter.reset_sequence()
    resets = router.resets
    adapter.run_query(make_query(2), "D1-CL")
    assert calls[-1].prev_action is calls[-1].prev_chunk is None and router.resets >= resets
    adapter.run_query(make_query(3), "D1-CL")
    steps = adapter.reuse.action.steps
    result = adapter.run_query(make_query(4), "D1-CL")
    assert result.reused and not adapter.last_graph_replayed and adapter.reuse.action.steps == steps + 1
    assert len(calls) == 13  # No boundary hooks when the whole query is skipped.
    adapter.run_query(make_query(5), "D1-CL")
    assert len(calls[-1].action_history) == 3
    np.testing.assert_array_equal(calls[-1].prev_action, result.executed_action)


@THOR
def test_live_router_recaptures_and_resets_previous_forces(tiny_adapter):
    adapter = tiny_adapter
    original = tuple(adapter.graphs.values())
    old_thresholds = adapter.router.thresholds.clone()
    live = CallableRouter(lambda slot, x, **_: x[0, 0].to(torch.int32), graph_capturable=True)
    live.base_policy = HighThresholds()
    adapter.set_router(live)
    assert adapter.capture_count == 2 and tuple(adapter.graphs.values()) != original
    assert not torch.equal(old_thresholds, adapter.router.thresholds)
    adapter.verify_inventory()
    captured = tuple(adapter.graphs.values())
    for i, (code, expected) in enumerate(((8, 8), (0, 2), (-6, 6), (0, 2), (4, 4), (0, 2))):
        q = replace(make_query(i, tag=2 if i == 3 else None), state=np.full(8, code, np.float32))
        adapter.run_query(q, "D1")
        histogram = adapter.collect_route_histogram()
        assert adapter.last_graph_replayed and histogram[f"W{expected}"] == sum(histogram.values()) > 0
    adapter.set_router(live)
    assert adapter.capture_count == 2 and tuple(adapter.graphs.values()) == captured
    adapter.router.set_slot_min_bits({"None/vision/0": 6})
    adapter.set_router(CallableRouter(lambda slot, x, *, out: out.fill_(2), graph_capturable=True))
    adapter.run_query(make_query(3, start=True), "D2")
    assert adapter.capture_count == 3 and adapter.collect_route_histogram()["W6"] == 1
    adapter.router.route_bits[0].fill_(2)
    with pytest.raises(RuntimeError, match="precision floor W6"):
        adapter.collect_route_histogram()
    adapter.set_router(lambda slot, x: 2)
    adapter.run_query(make_query(3, start=True), "D2")
    assert adapter.capture_count == 4 and not adapter.last_graph_replayed
    assert adapter.collect_route_histogram()["W2"] == 2  # Legacy callbacks can opt out of floors.
    adapter.set_router(QueryRouter(lambda ctx: "w8"))
    adapter.run_query(make_query(1, start=True), "D2")
    assert adapter.capture_count == 4 and adapter.last_graph_replayed
    adapter.verify_inventory()


@THOR
@pytest.mark.parametrize("block", [16, 32, 128])
def test_live_activation_spaces_for_identity_and_norm(block):
    slots = slots_for("cuda")
    x = torch.linspace(-1, 1, 50 * 256, device="cuda", dtype=torch.bfloat16).reshape(50, 256)
    weight = torch.linspace(.5, 1, 256, device="cuda", dtype=torch.bfloat16)
    for persistent in (False, True):
        norm = (x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-5) * weight).bfloat16()
        for mode, raw in (("identity", x), ("rmsnorm", norm)):
            data = produce_into(prepare_producer(x, mode, weight=weight if mode != "identity" else None,
                                                value_out=True, hadamard_block=block, persistent_rows=persistent,
                                                fp4=True, fp4_sums=True, fp8=False))
            slots.activate(CallableRouter(lambda slot, x: 4, activation_space="rotated"))
            torch.testing.assert_close(slots.activation_for_policy(data).float(), ref_block_fwht(raw, block),
                                       rtol=.012, atol=.012)
            if mode == "identity":
                torch.testing.assert_close(slots.activation_for_policy(replace(data, value_out=None)).float(),
                                           ref_block_fwht(raw, block), rtol=.012, atol=.012)
            slots.activate(CallableRouter(lambda slot, x: 4, activation_space="raw"))
            torch.testing.assert_close(slots.activation_for_policy(data).float(), raw.float(), rtol=.012, atol=.012)


@THOR
@pytest.mark.parametrize("interleaved", [False, True])
def test_live_activation_spaces_for_gated_down(interleaved):
    torch.manual_seed(19)
    slots = slots_for("cuda")
    x = torch.randn(80, 256, device="cuda", dtype=torch.bfloat16)
    wz = [torch.randn(256, 256, dtype=torch.bfloat16) * .03 for _ in range(3)]
    bank = pack_weights(wz[:2], interleave_gate_up=interleaved)
    plans = []
    for block in (0, 16):
        down = ResidualSliceLinear(pack_weight(wz[2], config=SliceLayerConfig(hadamard_block=block)))
        layer = FusedGateUpSliceLinear(bank, down, interleave_gate_up=interleaved)
        plan = layer.prepare(x, down_options={"value_out": True})
        plan.run()
        plans.append(plan)
    raw, rotated = (p.activation for p in plans)
    slots.activate(CallableRouter(lambda slot, x: 4, activation_space="rotated"))
    torch.testing.assert_close(slots.activation_for_policy(rotated).float(), ref_block_fwht(raw.value_out, 16),
                               rtol=.015, atol=.008)
    slots.activate(CallableRouter(lambda slot, x: 4, activation_space="raw"))
    torch.testing.assert_close(slots.activation_for_policy(rotated), raw.value_out, rtol=.015, atol=.008)


@THOR
@torch.inference_mode()
def test_activation_router_on_forked_stream():
    slots = slots_for("cuda", anchors=False)
    policy = CallableRouter(lambda slot, x, out: out.copy_((x[0, 0] > 0).to(torch.int32) * 6),
                            graph_capturable=True, activation_space="raw", enforce_min_bits=False)
    policy.base_policy = HighThresholds()
    slots.activate(policy)
    x = torch.ones((8, 256), device="cuda", dtype=torch.bfloat16)
    producers = [prepare_producer(x, value_out=True, hadamard_block=16,
                                  **slots.producer_options(key)) for key in KEYS[:2]]
    side, fork, join = torch.cuda.Stream(), torch.cuda.Event(), torch.cuda.Event()

    def produce(i):
        produce_into(producers[i])
        slots.select_live_graph(KEYS[i], producers[i])

    def run():
        slots.route_bits[2:].fill_(2)
        fork.record()
        side.wait_event(fork)
        produce(0)
        with torch.cuda.stream(side):
            produce(1)
            join.record()
        torch.cuda.current_stream().wait_event(join)
        slots.route_bits[2:3].copy_(slots.route_bits[:1])

    run()
    graph = FlatGraphRunner(allow_fork_join=True).capture(run)
    for scalar, bits in ((2, 6), (-2, 2), (3, 6)):
        x.fill_(scalar)
        slots.reset_forced_bits_to_base()
        graph.replay()
        assert slots.route_bits.tolist() == [bits] * 3


def test_nvml_ctypes_version_fallback_and_multi_process_stride(monkeypatch):
    class Fn:
        def __init__(self, fn):
            self.fn = fn

        def __call__(self, *args):
            return self.fn(*args)

    def processes(_handle, size, rows):
        count = ctypes.cast(size, ctypes.POINTER(ctypes.c_uint))
        if rows is None:
            count[0] = 2
            return 7
        rows[0], rows[1] = _ProcessInfo(os.getpid() + 1, 123, 0, 0), _ProcessInfo(os.getpid(), 456, 0, 0)
        count[0] = 2
        return 0

    fake = SimpleNamespace(nvmlInit_v2=Fn(lambda: 0), nvmlShutdown=Fn(lambda: 0),
                           nvmlDeviceGetHandleByIndex_v2=Fn(lambda _index, _handle: 0),
                           nvmlDeviceGetComputeRunningProcesses_v3=Fn(lambda *a: 3),
                           nvmlDeviceGetComputeRunningProcesses_v2=Fn(processes))
    monkeypatch.setattr(ctypes, "CDLL", lambda _: fake)
    monkeypatch.setitem(sys.modules, "pynvml", None)
    with NVMLSampler() as sampler:
        assert isinstance(sampler.nv, _CTypesNVML)
        assert sampler.sample() == 456
    assert _ProcessInfo.usedGpuMemory.offset == ctypes.alignment(ctypes.c_ulonglong)


@THOR
def test_live_nvml_ctypes_fallback(monkeypatch):
    monkeypatch.setitem(sys.modules, "pynvml", None)
    with NVMLSampler() as sampler:
        x = torch.zeros(1 << 20, device="cuda")
        torch.cuda.synchronize()
        assert isinstance(sampler.nv, _CTypesNVML)
        assert sampler.sample() >= x.nbytes
