"""Paired closed-loop GR00T with only the backbone VLM floor raised from W2 to W4."""

import argparse
from collections import Counter
import gzip
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

from groot_exact import (
    CHECKPOINT, PLAN_PATH, WEST_SOURCE, Controller, bank_factory, digest, file_digest,
    load_policy, release_aux, save, session_class, trace_query,
)
from qg128_port_graph import VLM_SLOT_PREFIXES


HORIZON = 520
REPLAN = 8
STATE_FIELDS = ("x", "y", "z", "roll", "pitch", "yaw", "gripper")
CAMERAS = ("agentview_image", "robot0_eye_in_hand_image")
VLM_PROJECTION_PREFIX = "backbone.model.model."


def floor_widths(name, widths):
    return [4 if width == 2 and name.startswith(VLM_PROJECTION_PREFIX) else width for width in widths]


def settle(suite, task_id, init_id):
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    task = suite.get_task(task_id)
    initial = suite.get_task_init_states(task_id)[init_id]
    bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    seed = 20261129 + task_id * 1000 + init_id
    random.seed(seed)
    np.random.seed(seed)
    env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=256, camera_widths=256,
                             ignore_done=True, render_gpu_device_id=0)
    try:
        env.seed(seed)
        env.reset()
        obs = env.set_init_state(initial)
        for _ in range(10):
            obs, *_ = env.step((0., 0., 0., 0., 0., 0., -1.))
        if env.check_success():
            raise ValueError("Initial scene is already complete after settling")
        receipt = dict(task_id=task_id, init_id=init_id, instruction=task.language, episode_seed=seed,
                       bddl_sha256=file_digest(bddl), initial_state_sha256=digest(initial),
                       settled_state_sha256=digest(env.get_sim_state()),
                       settled_camera_sha256={key: digest(obs[key]) for key in CAMERAS})
        return env, obs, receipt
    except BaseException:
        env.close()
        raise


def observation(raw, prompt):
    from gr00t.eval.sim.LIBERO.libero_env import LiberoEnv

    class Language:
        _task_description = prompt

    mapped = LiberoEnv._process_observation(Language(), raw)
    video = {k: np.ascontiguousarray(mapped[f"video.{k}"], dtype=np.uint8)[None, None]
             for k in ("image", "wrist_image")}
    state = {k: np.ascontiguousarray(mapped[f"state.{k}"], dtype=np.float32)[None, None] for k in STATE_FIELDS}
    values = np.concatenate([state[key].reshape(-1) for key in STATE_FIELDS])
    return dict(video=video, state=state, language={"annotation.human.action.task_description": [[prompt]]}), values


def request(raw, episode, index):
    obs, state = observation(raw, episode["instruction"])
    seed = episode["episode_seed"] * 1000 + index
    noise = torch.randn((1, 40, 132), generator=torch.Generator().manual_seed(seed),
                        device="cpu", dtype=torch.float32).bfloat16()
    # Frame here is the index in the observation stream received by the policy.
    # The physics frame is recorded independently and advances by REPLAN.
    meta = dict(sequence=f't{episode["task_id"]:02d}-i{episode["init_id"]:02d}', frame=index, query=index,
                instruction=episode["instruction"], seed=seed)
    return meta, obs, noise, state


def prepare_runtime(policy, first, source, out):
    from qg128_native_port import NativePort
    from qg128_port_model_fusions import groot_fusions

    anchor = json.loads((source / "QG128-full/installation.json").read_bytes())
    aux = release_aux(policy, first[1])
    policy.model = None
    torch.cuda.empty_cache()
    original_plan = json.loads(PLAN_PATH.read_bytes())
    plan = {name: floor_widths(name, widths) for name, widths in original_plan.items()}
    promoted = [name for name in original_plan if original_plan[name] != plan[name]]
    if len(promoted) != 52:
        raise ValueError(f"Expected 52 VLM W2 projections, got {len(promoted)}")
    port = NativePort()
    encodings = []
    runtime = session_class()(CHECKPOINT, aux, plan, bank_factory(encodings, port))
    runtime.prepare_gate_pairs(port)
    port.freeze()
    runtime.native_port = port
    groot_fusions(runtime)
    runtime.prepare_dynamic()
    expected_encodings = [
        {**bank, "widths": sorted(set(floor_widths(bank["name"], bank["widths"])))}
        for bank in anchor["packed_banks"]
    ]
    if encodings != expected_encodings:
        mismatches = [{"actual": actual, "expected": expected} for actual, expected in
                      zip(encodings, expected_encodings) if actual != expected]
        save(out / "packed-bank-mismatches.json", dict(actual=len(encodings), expected=len(expected_encodings),
                                                       mismatches=mismatches))
        raise ValueError("Packed banks changed beyond the 52 VLM promotions")
    if original_plan != anchor["per_projection_plan"]:
        raise ValueError("The original exact-v8 locked precision table differs")
    if file_digest(PLAN_PATH) != anchor["West_plan_sha256"] or file_digest(
        WEST_SOURCE / "flash_rt/models/groot_n17/slice_pipeline.py"
    ) != anchor["West_pipeline_sha256"]:
        raise ValueError("The exact-v8 specialized frontend or static plan differs")
    if file_digest(Path(os.environ["FLASHRT_FRAGMENT_CATALOG"])) != anchor["fragment_catalog_sha256"]:
        raise ValueError("The exact-v8 A16 fragment catalog differs")
    save(out / "installation.json", dict(
        checkpoint_sha256=file_digest(CHECKPOINT / "manifest.json"), packed_banks=encodings,
        per_projection_plan=plan, action_step_widths=runtime.denoise_width,
        denoise_optimization=port.denoise_receipt(), task_prompt=aux["metadata"]["instruction"],
        exact_v8_anchor=str(source), anchor_installation_sha256=file_digest(source / "QG128-full/installation.json"),
        prompt_input_ids=aux["input_ids"].tolist(), selected_camera_geometry=aux["grid_thw"].tolist(),
        vlm_promoted_projection_count=len(promoted), vlm_promoted_projection_names=promoted,
    ))
    return Controller(policy, runtime, aux, enabled=False)


def prewarm(session, obs, episode, anchor, out):
    graphs = session.graphs
    calibration = json.loads((anchor / "QG128-full/router-calibration.json").read_bytes())
    for labels, cuts in zip(calibration["graph_labels"], calibration["cuts"], strict=True):
        graphs.calibration_by_slot.update(zip(labels, cuts, strict=True))
    for enabled in (False, True):
        session.enabled = enabled
        for index in range(4):
            session.query(request(obs, episode, index), -1)
    expected = len(graphs.graphs)
    reference = json.loads((anchor / "QG128-full/actual_graph_dispatch.json").read_bytes())
    reference = next(row["router"] for row in reference if row["stage"] == ["prefix"])
    prefix = graphs.audit_by_label[("prefix",)]
    prefix_audit = next(row["router"] for row in graphs.captures if row["stage"] == ["prefix"])
    prefix_expected = [
        4 if bit == 2 and slot.startswith(VLM_SLOT_PREFIXES) else bit
        for slot, bit in zip(reference["labels"], reference["selected"], strict=True)
    ]
    if prefix.labels != reference["labels"] or prefix_audit["selected"] != prefix_expected:
        raise ValueError("GR00T prefix locked widths changed beyond VLM W2 promotions")
    indices = [j for j, name in enumerate(prefix.labels) if name.startswith(VLM_SLOT_PREFIXES)]
    fallback = [row for row in prefix.branches if row["bits"] == 2 and row["slot"].startswith(VLM_SLOT_PREFIXES)]
    if len(indices) != 40 or len(fallback) != 40 or any(row["executed_bits"] != 4 for row in fallback):
        raise ValueError("All 40 VLM slots must map the W2 scorer fallback to real W4 execution")
    session.floor_reference = dict(
        slot_labels=[prefix.labels[j] for j in indices],
        slot_indices=indices,
        original_widths=[reference["selected"][j] for j in indices],
        executed_widths=[prefix_audit["selected"][j] for j in indices],
        promotions=sum(reference["selected"][j] == 2 for j in indices),
    )
    if session.floor_reference["promotions"] != 10 or 2 in session.floor_reference["executed_widths"]:
        raise ValueError("Expected exactly ten W2 selects to move to W4, with no VLM W2 left")
    session.locked_prefix_widths = prefix_expected
    trace_checks = {}
    for enabled in (False, True):
        session.enabled = enabled
        graphs.use_audit = True
        evidence = []
        for index in range(2):
            action = session.query(request(obs, episode, index), -2)
            evidence.append(dict(action_shape=list(action.shape), **session.last_events,
                                 gpu_routed_slots=graphs.audited_slots()))
        graphs.use_audit = False
        name = "D1" if enabled else "D2"
        save(out / f"warm-audit-{name}.json", evidence)
        items = [request(obs, episode, i) for i in range(2)]
        trace_path = out / f"warm-trace-{name}.json.gz"
        trace = trace_query(trace_path, session, items, 1)
        with gzip.open(trace_path, "rt", encoding="utf-8") as stream:
            events = json.load(stream)["traceEvents"]
        one_plane_packets = sum(
            "qg128_transcode<1," in row.get("name", "") for row in events if row.get("cat") == "kernel"
        )
        if one_plane_packets:
            raise ValueError(f"An actual W2 packet ran in the closed-loop Graph trace: {name}")
        trace_checks[name] = dict(one_plane_w2_transcodes=one_plane_packets, **trace)
        save(out / f"warm-trace-{name}.json", trace)
    if len(graphs.graphs) != expected:
        raise ValueError("Audit unexpectedly captured a new graph")
    save(out / "graph-captures.json", graphs.captures)
    save(out / "vlm-floor-proof.json", dict(status="PASS", **session.floor_reference,
                                           source_prefix=reference["selected"], mapped_prefix=prefix_expected,
                                           gpu_audit_with_physical_children=prefix_audit,
                                           fallback_children_w2_routed_to_w4=len(fallback), trace_checks=trace_checks))
    return expected


def rollout(suite, session, arm, task_id, init_id, horizon, out, graph_count):
    from gr00t.eval.sim.LIBERO.libero_env import invert_gripper_action, normalize_gripper_action

    out.mkdir(parents=True)
    env, obs, episode = settle(suite, task_id, init_id)
    started = time.perf_counter()
    session.enabled = arm == "D1"
    session.clear()
    query_rows, chunks, controls, eef = [], [], [], []
    hit_counts = Counter({"compute": 0, "step": 0, "chunk": 0})
    try:
        success = False
        while len(controls) < horizon and not success:
            index = len(query_rows)
            item = request(obs, episode, index)
            meta, _, noise, _ = item
            noise_sha = digest(noise.view(torch.uint16).numpy())
            torch.cuda.synchronize()
            before = time.perf_counter_ns()
            action = session.query(item, init_id)
            torch.cuda.synchronize()
            ms = (time.perf_counter_ns() - before) / 1_000_000
            receipt = session.last_events
            if len(session.graphs.graphs) != graph_count or receipt["graph_replay_count"] != 5:
                raise ValueError("Unexpected graph plan during closed-loop queries")
            routes = Counter(event["route"] for event in receipt["events"])
            if (arm == "D2" and routes != {"compute": 4}) or (not index and routes["chunk"]):
                raise ValueError("Unexpected residual reuse in D2 or at the initial query")
            prefix = session.graphs.graphs[("prefix",)]
            gpu_selected = prefix.desired[:len(prefix.labels)].cpu().tolist()
            floor = session.floor_reference
            selected_vlm = [gpu_selected[j] for j in floor["slot_indices"]]
            if gpu_selected != session.locked_prefix_widths:
                raise ValueError("Live CUDA Graph scorer selected a different locked prefix width")
            selection = {key: floor[key] for key in ("slot_labels", "original_widths", "promotions")}
            selection["executed_widths"] = selected_vlm
            query_rows.append(dict(query=index, sim_step=len(controls), query_seed=meta["seed"], noise_sha256=noise_sha,
                                   time_ms=ms, vlm_floor=selection, **receipt))
            chunks.append(action)
            hit_counts.update(routes)
            for raw in action[:REPLAN]:
                control = invert_gripper_action(normalize_gripper_action(raw.copy()))
                obs, *_ = env.step(control)
                controls.append(control)
                eef.append(np.asarray(obs["robot0_eef_pos"]).copy())
                success = bool(env.check_success())
                if success or len(controls) == horizon:
                    break
        np.savez_compressed(out / "trajectory.npz", predicted_actions=chunks, applied_controls=controls,
                            eef_positions=eef, terminal_state=env.get_sim_state(),
                            **{f"terminal_{key}": obs[key] for key in CAMERAS})
        result = dict(model="groot", arm=arm, status="COMPLETE", success=success, horizon=horizon,
                      simulator_steps=len(controls), replan=REPLAN, query_count=len(query_rows),
                      terminal_state_sha256=digest(env.get_sim_state()), reuse_hits=dict(hit_counts),
                      queries=query_rows, wall_s=time.perf_counter() - started, **episode)
        save(out / "episode.json", result)
        print(f"{arm} task {task_id} init {init_id} success={success} steps={len(controls)} hits={dict(hit_counts)}", flush=True)
        return result
    finally:
        env.close()


def compare(first, second):
    fields = ("task_id", "init_id", "episode_seed", "initial_state_sha256", "settled_state_sha256",
              "settled_camera_sha256", "instruction")
    if any(first[key] != second[key] for key in fields):
        raise ValueError("D1 and D2 initial LIBERO state differs")
    for a, b in zip(first["queries"], second["queries"]):
        if any(a[key] != b[key] for key in ("query", "query_seed", "noise_sha256", "sim_step")):
            raise ValueError("D1 and D2 reached matched query indices with different seeds or noise")


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", type=int, choices=(0, 9))
    p.add_argument("out", type=Path)
    p.add_argument("anchor", type=Path)
    p.add_argument("--inits", type=int, nargs="+", default=list(range(5)))
    p.add_argument("--horizon", type=int, default=HORIZON)
    args = p.parse_args()
    sys.path.append(os.environ["VLA_GROOT_SIM_SITE"])
    import libero.libero
    libero.libero._assets_path_cache = libero.libero.get_libero_path("assets")
    from libero.libero import benchmark

    if torch.cuda.get_device_name() != "NVIDIA GeForce RTX 5090":
        raise ValueError("Physical Xubo RTX 5090 is required")
    torch.set_num_threads(1)
    suite = benchmark.get_benchmark_dict()["libero_10"](task_order_index=0)
    env, obs, proof = settle(suite, args.task, args.inits[0])
    env.close()
    policy, _ = load_policy(CHECKPOINT)
    session = prepare_runtime(policy, request(obs, proof, 0), args.anchor, args.out)
    graphs = prewarm(session, obs, proof, args.anchor, args.out)
    print(f"Warm exact-v8 task prompt and {graphs} CUDA Graphs", flush=True)
    pairs = []
    for init_id in args.inits:
        pair = {}
        for arm in (("D1", "D2") if init_id % 2 == 0 else ("D2", "D1")):
            ep = args.out / arm / f"t{args.task:02d}-i{init_id:02d}"
            pair[arm] = rollout(suite, session, arm, args.task, init_id, args.horizon, ep, graphs)
        compare(pair["D1"], pair["D2"])
        pairs.append(dict(init_id=init_id, D1=pair["D1"]["success"], D2=pair["D2"]["success"]))
    save(args.out / "paired-success.json", dict(task_id=args.task, status="PASS", pairs=pairs))


if __name__ == "__main__":
    main()
