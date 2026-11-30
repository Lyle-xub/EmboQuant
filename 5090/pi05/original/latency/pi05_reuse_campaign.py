"""Matched two-band π0.5 QG128 replay with actual SBQ action residuals."""

from collections import Counter
import csv
import os
import time

import numpy as np
import torch

from rtx_pi05 import library as native_library

from pi05_qg128_gate_band import TWO
from pi05_uniform_w4a4_fused import full
from sbq_reuse import ResidualSchedule


ALL_COMPUTE = (("compute", None),) * 10
DIFFUSION_SHAPE = (10, 32)
ACTION_SHAPE = (10, 7)


def marker(route, bits):
    return bits if route == "compute" else -bits - (16 if route == "chunk" else 0)


class ActionResiduals:
    def __init__(self, runtime, library=None):
        from flash_rt.core.cuda_buffer import CudaBuffer

        self.runtime = runtime
        self.pipe = runtime.pipe
        self.buffer = self.pipe.bufs["decoder_x"]
        self.elements = 10 * 1024
        self.plan = ALL_COMPUTE
        self.needed = frozenset()
        if library is not None:
            self.library = native_library("residual", library)
            self.before = CudaBuffer.empty(self.elements, np.uint16, managed=False)
            self.saved = [CudaBuffer.empty(self.elements, np.uint16, managed=False) for _ in self.plan]

    def skips(self, step):
        return self.plan[step][0] != "compute"

    def marker(self, step, bits):
        return marker(self.plan[step][0], bits)

    def wrap(self, step, body):
        runtime, pipe = self.runtime, self.pipe
        route, source = self.plan[step]
        if route == "compute" and step not in self.needed:
            return body

        def run():
            if route == "compute":
                runtime.copy_ptr(self.before.ptr, self.buffer.ptr, self.elements * 2, runtime.raw,
                                 "snapshot current π0.5 decoder input")
                body()
                runtime.check(self.library.flashrt_stack_delta(
                    self.buffer.ptr.value, self.before.ptr.value, self.saved[step].ptr.value,
                    self.elements, runtime.raw,
                ), "save computed π0.5 decoder residual")
            else:
                pipe.fvk.residual_add(self.buffer.ptr.value, self.saved[source].ptr.value, self.elements,
                                      stream=runtime.stream.cuda_stream)
                # The current step's norm, output projection, and Euler update still run.
                runtime.bank.residual_norm.final_norm(
                    self.buffer.ptr.value, pipe._rms_ones_dec.ptr.value,
                    pipe._style_slice_ptr("decoder_style_final", step), pipe.bufs["x_normed_buf"].ptr.value,
                    pipe.bufs["gate_buf"].ptr.value, 10, 1024, 1.e-6, runtime.stream.cuda_stream,
                )
        return run


def run_reuse_campaign(args, router, data, manifest, ids, identity, details):
    from torch.profiler import ProfilerActivity, profile
    from pi05_dynamic_router import SLOTS, get_json

    save = full.sbq.save
    out, runtime, bank = args.out, router.runtime, router.bank
    fragment = os.environ.get("QMQ_BACKEND") == "fragment"
    stream = runtime.stream
    anchor = args.run.parent / "20261129-pi05-qg128-gate-band/arms/pi05/paired-v2"
    config = get_json(anchor / "actual-config.json")
    if any(config[key] != value for key, value in {**identity, **bank.memory(), **details}.items()):
        raise ValueError("The physical bank or frozen two-band anchor differs")
    route = np.asarray(config["forced_routes"], dtype=np.int32)
    observations = manifest["observations"]
    count = len(observations)
    if route.shape != (count, len(SLOTS)) or not np.isin(route, [2, 4, 6, 8]).all():
        raise ValueError("Missing full locked two-band route table")
    lock = torch.from_numpy(route // 2 - 1).cuda()
    router.forced = torch.empty(len(SLOTS), device="cuda", dtype=torch.int32)
    bank.band_arm = TWO

    only_arm = os.environ.get("QMQ_ONLY_ARM")
    if only_arm not in (None, "D1", "D2"):
        raise ValueError("QMQ_ONLY_ARM must be D1 or D2")
    arms = (only_arm,) if only_arm else ("D1", "D2")
    controllers = {arm: ResidualSchedule((), range(6), (24, 24)) for arm in arms}
    residual_library = args.run / "build/pi05/libflashrt_slice_residual.so"
    residuals = {arm: ActionResiduals(runtime, residual_library if arm == "D1" else None) for arm in arms}
    prior_inputs = get_json(anchor / "inputs-read.json")
    actions_ref = np.load(anchor / "actions.npz", allow_pickle=False)[TWO]
    timing_samples, traces, compiled = [], [], {}
    action_slots = [i for i, (stage, _) in enumerate(SLOTS) if stage == "action"]
    start_prepare = time.perf_counter()

    def capture(arm, signature, needed, index):
        state = residuals[arm]
        state.plan, state.needed = signature, needed
        router.action_residuals = state
        runtime.feed(*full.frozen_request(data, index))
        stream.synchronize()
        started = time.perf_counter()
        if fragment:
            bank.direct_capture_receipts = []
        try:
            graph, proof = router.conditional_graph(False)
        finally:
            if fragment:
                fragment_calls = bank.direct_capture_receipts
                bank.direct_capture_receipts = None
        expected_projections = {slot: (0 if signature[SLOTS[slot][1]][0] != "compute" else 72)
                                for slot in action_slots}
        branches = [row for row in proof if row["slot"] in action_slots]
        if len(proof) != 4 * len(SLOTS) or graph.nodes < 1 or any(
            row["projections"] != expected_projections[row["slot"]] for row in branches
        ):
            raise ValueError("Physical action projections differ from the CUDA Graph schedule")
        evidence = dict(arm=arm, graph_nodes=graph.nodes, slots=len(SLOTS), branches=proof,
                        signature=signature, residual_producers=sorted(needed),
                        capture_seconds=time.perf_counter() - started)
        if fragment:
            evidence["fragment_calls"] = fragment_calls
        print("captured", arm, signature, graph.nodes, flush=True)
        return graph, evidence

    def invoke(arm, rep, index, *, qualify=False, allow_capture=False):
        ctrl = controllers[arm]
        ctrl.widths = tuple(int(bits) for bits in route[index, action_slots])
        front, wrist, noise = request = full.frozen_request(data, index)
        observation = observations[index]
        signature, events, distance, needed, pending = ctrl.begin(
            arm == "D1", rep, index, observation, (front, wrist), data["state"][index],
        )
        key = arm, signature, frozenset(needed)
        if key not in compiled:
            if not allow_capture:
                raise ValueError("Unexpected reuse pattern during timed replay")
            compiled[key] = capture(*key, index)
        graph, _ = compiled[key]
        router.forced.copy_(lock[index])
        runtime.feed(*request)
        input_witness = None
        if qualify:
            source = {name: full.sbq.digest(data[name][index]) for name in ("front224", "wrist224", "noise_pi05", "state")}
            if any(observation["sha256"][name] != checksum for name, checksum in source.items()):
                raise ValueError("π0.5 CPU input hash differs from the fixture")
            input_witness = dict(index=index, source_sha256=source, prompt_token_ids=ids, **runtime.input_witness(noise))
            if input_witness != prior_inputs[index]:
                raise ValueError("Physical π0.5 observation/noise buffers differ from the anchor")
        graph.replay(runtime.raw)
        action = runtime.read()
        ctrl.commit(pending)
        return action, events, distance, input_witness

    def verify(arm, sample, rep, index):
        action, events, distance, _ = sample
        gpu_widths = router.desired.cpu().numpy().copy()
        gpu_actions = router.executed.cpu().numpy()[action_slots].copy()
        expected = [marker(event["route"], event["bits"]) for event in events]
        if (action.shape != ACTION_SHAPE or not np.isfinite(action).all()
                or not np.array_equal(gpu_widths, route[index]) or not np.array_equal(gpu_actions, expected)):
            raise ValueError((arm, index, action.shape, gpu_widths, gpu_actions, expected))
        hits = Counter(event["route"] for event in events)
        for event in events:
            source = event["source"]
            if event["route"] == "chunk" and (
                observations[index]["sequence_start"] or source["rep"] != rep
                or source["sequence"] != observations[index]["sequence"] or source["request"] != index - 1
                or source["step"] != event["step"] or source["bits"] != event["bits"]
            ):
                raise ValueError(("invalid across-query source", event))
            if event["route"] == "step" and (
                source["request"] != index or source["step"] != event["step"] - 1
                or source["bits"] != event["bits"] or events[source["step"]]["route"] != "compute"
            ):
                raise ValueError(("invalid adjacent source", event))
        if arm == "D2" and hits != {"compute": 10}:
            raise ValueError("Reuse-off replay skipped a denoise stack")
        return dict(arm=arm, rep=rep, index=index, sequence=int(observations[index]["sequence"]),
                    frame=int(observations[index]["frame"]), sequence_start=observations[index]["sequence_start"],
                    actual_gpu_locked_widths=gpu_widths.tolist(), actual_gpu_action_markers=gpu_actions.tolist(),
                    compute_steps=hits["compute"], adjacent_hits=hits["step"], cross_hits=hits["chunk"],
                    feature_distance=distance, events=events)

    inputs = {arm: [] for arm in controllers}
    for index in range(count):
        for arm in controllers:
            result = invoke(arm, -2, index, qualify=True, allow_capture=True)
            verify(arm, result, -2, index)
            inputs[arm].append(result[3])
    save(out / "inputs-read.json", inputs)
    save(out / "route-proof.json", dict(slots=SLOTS, locked_routes=route.tolist(),
                                         graphs=[proof for _, proof in compiled.values()]))
    for index in range(count):
        for arm in controllers:
            verify(arm, invoke(arm, -1, index), -1, index)

    setup_seconds = time.perf_counter() - start_prepare
    actions = {arm: [] for arm in controllers}
    for rep in range(manifest["repetitions"]):
        for index in range(count):
            order = arms if (rep + index) % 2 == 0 else arms[::-1]
            for arm in order:
                stream.synchronize()
                start = time.perf_counter_ns()
                result = invoke(arm, rep, index)
                wall = (time.perf_counter_ns() - start) / 1.e6
                evidence = verify(arm, result, rep, index)
                actions[arm].append(result[0].copy())
                traces.append(evidence)
                timing_samples.append({key: evidence[key] for key in ("arm", "rep", "index", "sequence", "frame",
                                        "compute_steps", "adjacent_hits", "cross_hits")} | {"wall_ms": wall})

    totals = {arm: {key: sum(row[key] for row in traces if row["arm"] == arm)
                    for key in ("compute_steps", "adjacent_hits", "cross_hits")} for arm in controllers}
    if "D1" in totals and (not totals["D1"]["adjacent_hits"] or not totals["D1"]["cross_hits"]):
        raise ValueError("D1 did not exercise both reuse levels")
    values = {arm: np.stack(action_rows) for arm, action_rows in actions.items()}
    np.savez_compressed(out / "actions.npz", **values)
    save(out / "samples.json", timing_samples)
    with (out / "samples.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=timing_samples[0].keys())
        writer.writeheader()
        writer.writerows(timing_samples)
    save(out / "reuse-events.json", traces)
    if "D2" in values:
        delta_anchor = values["D2"].astype(np.float64) - actions_ref
        exact = bool(np.array_equal(values["D2"], actions_ref))
        error = dict(d2_anchor_max_abs=float(np.abs(delta_anchor).max()), d2_anchor_bit_exact=exact)
        if "D1" in values:
            delta = values["D1"].astype(np.float64) - values["D2"]
            error.update(paired_mae=float(np.abs(delta).mean()), paired_rmse=float(np.sqrt(np.square(delta).mean())),
                         paired_max_abs=float(np.abs(delta).max()),
                         paired_per_request_max_abs=np.abs(delta).max(axis=(1, 2)).tolist())
        save(out / "action-error.json", error)
        if not fragment and not exact:
            raise ValueError("D2 action values changed from the two-band anchor")

    profile_order = []
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for index in range(count):
            for arm in controllers:
                result = invoke(arm, -3, index)
                profile_order.append(verify(arm, result, -3, index))
        stream.synchronize()
    launches = sum(row.count for row in prof.key_averages() if "GraphLaunch" in row.key)
    if launches != len(profile_order):
        raise ValueError(("Unexpected CUDA Graph launch count", launches))
    prof.export_chrome_trace(str(out / "graph-trace.json.gz"))
    save(out / "profile-order.json", profile_order)

    if "D2" in controllers:
        full_graph, _ = compiled["D2", ALL_COMPUTE, frozenset()]
        router.forced.fill_(-1)
        unlocked = []
        for index in range(count):
            value = full.run_query(runtime, full_graph, data, index)
            choices = router.desired.cpu().numpy().copy()
            markers = router.executed.cpu().numpy()[action_slots].copy()
            if not (np.isin(choices, [2, 4, 6, 8]).all() and np.array_equal(choices[action_slots], markers)
                    and value.shape == ACTION_SHAPE and np.isfinite(value).all()):
                raise ValueError("Unlocked real-time π0.5 GPU route failed")
            unlocked.append(dict(index=index, gpu_selected_widths=choices.tolist(), actual_gpu_action_markers=markers.tolist()))
        save(out / "unlocked-router-audit.json", unlocked)
        if os.environ.get("QMQ_LIVE_ROUTER") == "1":
            import live_probe

            live_probe.pi05(out, router, range(count),
                            lambda index: full.run_query(runtime, full_graph, data, index), action_slots)
    save(out / "actual-config.json", dict(
        **identity, **bank.memory(), **details, status="PASS", band_arm=TWO, arms=list(controllers),
        **({"fragment_kernel": bank.direct_metadata()} if fragment else {}),
        internal_shape=list(DIFFUSION_SHAPE), action_shape=list(ACTION_SHAPE), action_slots=action_slots,
        gpu_router_slots=len(SLOTS), forced_routes=route.tolist(), counts=totals,
        residual_policy=dict(cross_candidates=list(range(6)), camera_sample_stride=[24, 24], camera_mean_l1_max=0.10,
                             state_max_l1=0.35, same_precision=True, sequence_reset=True),
        graph_variants=len(compiled), profiled_cuda_graph_launches=launches,
        n_per_arm=len(values[arms[0]]), graph_prepare_and_warm_seconds=setup_seconds,
        anchor="20261129-pi05-qg128-gate-band/arms/pi05/paired-v2/gate-two-bands",
        cpu_timing="CPU decoded observation through route setup, graph replay, and normalized CPU actions",
    ))
    print({arm: (float(np.median([row["wall_ms"] for row in timing_samples if row["arm"] == arm])), totals[arm])
           for arm in controllers}, flush=True)
