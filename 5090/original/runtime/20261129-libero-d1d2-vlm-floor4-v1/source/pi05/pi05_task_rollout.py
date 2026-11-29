"""Closed-loop LIBERO-10 comparison with reference-locked two-band π0.5."""

from collections import Counter, OrderedDict
import ctypes as ct
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import random
import time

import cv2
import numpy as np
import torch

from pi05_qg128_gate_band import TWO
from pi05_reuse_campaign import ALL_COMPUTE, ActionResiduals, marker
from pi05_uniform_w4a4_fused import full
from sbq_reuse import ResidualSchedule


HORIZON = 520
ACTIONS_PER_QUERY = 10
INITIAL_STATES = range(5)
VLM_SLOTS = 45
SLOT_LABELS = [f"vision[{i}]" for i in range(27)] + [f"prefix[{i}]" for i in range(18)]


@lru_cache(maxsize=1)
def suite():
    import libero.libero
    from libero.libero import benchmark

    libero.libero._assets_path_cache = libero.libero.get_libero_path("assets")
    return benchmark.get_benchmark_dict()["libero_10"](task_order_index=0)


def task_id():
    return int(os.environ["PI05_TASK_ID"])


def task_prompt():
    return suite().get_task(task_id()).language


def digest(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def load_router_calibration(args, router):
    source = args.run.parent / "20261129-pi05-qg128-gate-band/arms/pi05/paired-v2/router-calibration.json"
    calibration = json.loads(source.read_text())
    with np.load(Path(__file__).parent / "mlp-weights.npz", allow_pickle=False) as weights:
        network = [weights[key].astype(np.float32).copy() for key in ("w1", "b1", "w2")]
    scales = np.asarray(calibration["scales"], dtype=np.float32)
    bias = np.asarray(calibration["bias"], dtype=np.float32)
    if len(scales) != 55 or bias.shape != (55, 4):
        raise ValueError("Invalid frozen two-band calibration")
    if calibration["weights_sha256"] != full.sbq.file_sha(Path(__file__).parent / "mlp-weights.npz"):
        raise ValueError("The archived learned controller weights changed")
    router.device_scales = torch.from_numpy(scales).cuda()
    router.bias = torch.from_numpy(bias).cuda()
    router.weights = torch.from_numpy(np.concatenate([value.ravel() for value in network])).cuda()
    router.network_host, router.bias_host = network, bias
    return calibration


def observation(raw):
    frame = [np.ascontiguousarray(raw[name][::-1, ::-1])
             for name in ("agentview_image", "robot0_eye_in_hand_image")]
    images = tuple(cv2.resize(im, (224, 224), interpolation=cv2.INTER_AREA) for im in frame)
    quat = np.asarray(raw["robot0_eef_quat"], dtype=np.float32)
    w = np.clip(quat[3], np.float32(-1), np.float32(1))
    den = np.sqrt(np.float32(1) - w * w)
    angle = (quat[:3] / den) * (np.float32(2) * np.arccos(w)) if den > 1e-10 else np.zeros(3, dtype=np.float32)
    state = np.concatenate((raw["robot0_eef_pos"], angle, raw["robot0_gripper_qpos"])).astype(np.float32)
    return images, state


def make_env(initial_id, seed):
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    task = suite().get_task(task_id())
    task_bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    initial = suite().get_task_init_states(task_id())[initial_id]
    random.seed(seed)
    np.random.seed(seed)
    env = OffScreenRenderEnv(bddl_file_name=str(task_bddl), camera_heights=256, camera_widths=256)
    try:
        env.seed(seed)
        env.reset()
        raw = env.set_init_state(initial)
        for _ in range(10):
            raw, *_ = env.step([0, 0, 0, 0, 0, 0, -1])
        return env, raw, dict(initial_state_sha256=digest(initial), settled_state_sha256=digest(env.get_sim_state()),
                             bddl_sha256=full.sbq.file_sha(task_bddl))
    except BaseException:
        env.close()
        raise


class Denoiser:
    def __init__(self, args, router, warm_request):
        self.router = router
        self.runtime = router.runtime
        self.stream = self.runtime.stream
        self.router.bank.band_arm = TWO
        self.router.forced = torch.empty(55, device="cuda", dtype=torch.int32)
        self.cleanup = ct.CDLL(str(args.run / "build/pi05/libpi05_graph_cleanup.so"))
        self.cleanup.pi05_graph_destroy.argtypes = [ct.c_void_p]
        self.cleanup.pi05_graph_destroy.restype = ct.c_int
        self.residuals = {
            "D1": ActionResiduals(self.runtime, args.run / "build/pi05/libflashrt_slice_residual.so"),
            "D2": ActionResiduals(self.runtime),
        }
        self.controllers = {arm: ResidualSchedule((), range(6), (24, 24)) for arm in self.residuals}
        self.graphs = OrderedDict()
        self.capture_total = Counter()
        self.replays = Counter()
        self.warm_request = warm_request

    def graph(self, arm, signature, needed):
        key = arm, signature, frozenset(needed)
        if key in self.graphs:
            self.graphs.move_to_end(key)
            return self.graphs[key], 0.0
        start = time.perf_counter()
        state = self.residuals[arm]
        state.plan, state.needed = signature, needed
        self.router.action_residuals = state
        self.runtime.feed(*self.warm_request)
        self.stream.synchronize()
        if len(self.graphs) == 16:
            evict = next(key for key in self.graphs if key[0] == "D1")
            expired = self.graphs.pop(evict)
            self.runtime.check(self.cleanup.pi05_graph_destroy(expired.handle), "free bounded conditional graph")
        graph, proof = self.router.conditional_graph(False)
        if graph.nodes < 1 or len(proof) != 55 * 4:
            raise ValueError("Conditional π0.5 rollout graph incomplete")
        if any(row["projections"] != 72 * (signature[row["slot"] - 45][0] == "compute")
               for row in proof if row["slot"] >= 45):
            raise ValueError("Conditional π0.5 graph contains an extra/missing action stack")
        self.graphs[key] = graph
        self.capture_total[arm] += 1
        return graph, (time.perf_counter() - start) * 1000

    def query(self, arm, index, initial_id, images, state, noise, widths=None):
        control = self.controllers[arm]
        if arm == "D1":
            control.widths = tuple(widths[45:])
        else:
            control.widths = (0,) * 10
        signature, events, distance, needed, pending = control.begin(
            arm == "D1", initial_id, index, dict(sequence=initial_id, frame=index, sequence_start=index == 0), images, state,
        )
        graph, capture_ms = self.graph(arm, signature, needed)
        self.stream.synchronize()
        begin = time.perf_counter_ns()
        if widths is None:
            self.router.forced.fill_(-1)
        else:
            self.router.forced.copy_(torch.as_tensor(np.asarray(widths) // 2 - 1, dtype=torch.int32, device="cuda"))
        self.runtime.feed(*images, noise)
        graph.replay(self.runtime.raw)
        prediction = self.runtime.read()
        elapsed = (time.perf_counter_ns() - begin) / 1.e6
        self.replays[arm] += 1
        desired = self.router.desired.cpu().tolist()
        physical = self.router.executed.cpu().tolist()
        natural = self.router.natural.cpu().tolist()
        before_floor = self.router.before_floor.cpu().tolist()
        actual = physical[VLM_SLOTS:]
        expected = [max(4, bits) if slot < VLM_SLOTS else bits for slot, bits in enumerate(before_floor)]
        if desired != expected or physical[:VLM_SLOTS] != desired[:VLM_SLOTS]:
            raise ValueError("A device clamp or VLM branch marker differed")
        if before_floor != (natural if widths is None else widths):
            raise ValueError("The router chose a different pre-floor width")
        if arm == "D2":
            for event, bits in zip(events, desired[45:], strict=True):
                event["bits"] = bits
        if prediction.shape != (10, 7) or not np.isfinite(prediction).all() or len(desired) != 55 or any(bit not in (2, 4, 6, 8) for bit in desired):
            raise ValueError("Incomplete π0.5 action or GPU widths")
        if [marker(event["route"], event["bits"]) for event in events] != actual:
            raise ValueError("Physical GPU compute/reuse markers disagreed")
        control.commit(pending)
        counts = Counter(event["route"] for event in events)
        originals = before_floor[:VLM_SLOTS]
        executed = physical[:VLM_SLOTS]
        promoted = [slot for slot, (old, new) in enumerate(zip(originals, executed, strict=True)) if old == 2 and new == 4]
        floor = dict(original_widths=originals, executed_widths=executed, slot_labels=SLOT_LABELS,
                     promotions=len(promoted), promoted_slots=promoted, natural_widths=natural[:VLM_SLOTS])
        return prediction, dict(prediction_shape=list(prediction.shape), wall_ms=elapsed, capture_ms=capture_ms,
                                gpu_widths=desired, gpu_action_markers=actual, graph_nodes=graph.nodes,
                                gpu_natural_widths=natural, gpu_pre_floor_widths=before_floor, vlm_floor=floor,
                                compute_steps=counts["compute"], adjacent_hits=counts["step"],
                                cross_hits=counts["chunk"], feature_distance=distance, events=events)


def episode(root, runner, arm, initial_id, reference=None):
    seed = 20261129 + task_id() * 1000 + initial_id
    env, obs, identity = make_env(initial_id, seed)
    output = root / f"i{initial_id}" / arm
    output.mkdir(parents=True)
    query_rows, predictions, commands, positions, sim_states, done_flags, observations = [], [], [], [], [], [], []
    initial_images, initial_robot = observation(obs)
    identity.update(initial_front_sha256=digest(initial_images[0]), initial_wrist_sha256=digest(initial_images[1]),
                    initial_robot_state_sha256=digest(initial_robot))
    first_success = None
    started = time.perf_counter()
    try:
        if reference is not None and identity != reference["simulator_identity"]:
            raise ValueError("The paired initial state or camera pixels differ")
        for step in range(0, HORIZON, ACTIONS_PER_QUERY):
            index = len(query_rows)
            noise_seed = seed * 1000 + index
            noise = np.random.default_rng(noise_seed).standard_normal((10, 32), dtype=np.float32)
            images, robot = observation(obs)
            observations.append(robot)
            route = None if reference is None else reference["query_results"][index]["gpu_pre_floor_widths"]
            prediction, query = runner.query(arm, index, initial_id, images, robot, noise, route)
            query.update(query_index=index, action_index=step, noise_seed=noise_seed, noise_sha256=digest(noise),
                         front_sha256=digest(images[0]), wrist_sha256=digest(images[1]), robot_state_sha256=digest(robot),
                         after_first_success=first_success is not None, cuda_graph_replays=1)
            if reference is not None:
                d2 = reference["query_results"][index]
                if query["noise_sha256"] != d2["noise_sha256"] or query["gpu_widths"] != d2["gpu_widths"]:
                    raise ValueError("Per-query initial diffusion noise or applied floor route changed")
            predictions.append(prediction.copy())
            query_rows.append(query)
            for command in prediction:
                positions.append(np.asarray(obs["robot0_eef_pos"]).copy())
                sim_states.append(np.asarray(env.get_sim_state()).copy())
                obs, *_ = env.step(command)
                commands.append(command.copy())
                done = bool(env.check_success())
                done_flags.append(done)
                if done and first_success is None:
                    first_success = len(commands)
                if first_success is not None and arm == "D1":
                    break
            if first_success is not None and arm == "D1":
                break
        final_images, _ = observation(obs)
        terminal_state = env.get_sim_state()
    finally:
        env.close()
    np.savez_compressed(output / "trajectory.npz", executed_actions=commands, predicted_chunks=predictions,
                        eef_positions=positions, simulator_states=sim_states, success_predicate=done_flags,
                        query_robot_states=observations, initial_front=initial_images[0], initial_wrist=initial_images[1],
                        final_front=final_images[0], final_wrist=final_images[1], terminal_state=terminal_state)
    eligible = [q for q in query_rows if not q["after_first_success"]]
    summary = dict(arm=arm, suite="libero_10", task_id=task_id(), task=task_prompt(), init_id=initial_id,
                   episode_seed=seed, success=first_success is not None, first_success_step=first_success,
                   actions_to_success_or_timeout=first_success or HORIZON, executed_simulator_steps=len(commands),
                   horizon=HORIZON, actions_per_query=ACTIONS_PER_QUERY, settling_steps=10, query_results=query_rows,
                   qualifying_queries=len(eligible), extended_d2_reference=arm == "D2",
                   vlm_w2_to_w4=sum(q["vlm_floor"]["promotions"] for q in eligible), actual_vlm_w2=0,
                   simulator_identity=identity, elapsed_s=time.perf_counter()-started,
                   **{key: sum(q[key] for q in eligible) for key in ("compute_steps", "adjacent_hits", "cross_hits")})
    full.sbq.save(output / "episode.json", summary)
    print("EPISODE", arm, task_id(), initial_id, first_success, len(commands), len(query_rows),
          summary["adjacent_hits"], summary["cross_hits"], flush=True)
    return summary


def run_task_rollout(args, router, data, ids, identity, details):
    anchor = args.run.parent / "20261129-pi05-qg128-gate-band/arms/pi05/paired-v2"
    reference = json.loads((anchor / "actual-config.json").read_text())
    unchanged = {key: value for key, value in {**identity, **details}.items() if key != "extra_bf16_band_bytes"}
    if any(reference[key] != value for key, value in unchanged.items()):
        raise ValueError("The deployed checkpoint, router, or kernel calibration differs from the π0.5 anchor")
    runner = Denoiser(args, router, full.frozen_request(data, 0))
    runner.graph("D2", ALL_COMPUTE, frozenset())
    full.sbq.save(args.out / "actual-config.json", dict(
        **identity, **details, suite="libero_10", task_id=task_id(), prompt=task_prompt(), prompt_token_ids=ids,
        prefix_rows=router.pipe.encoder_seq_len, horizon=HORIZON, init_ids=list(INITIAL_STATES),
        action_rows=10, actions_per_query=ACTIONS_PER_QUERY, settle_steps=10, graph_cache_capacity=16,
        router_pair="D2 live/unforced pre-floor route by query ordinal; D1 scores live and executes that same pre-floor route through the device clamp",
        vlm_floor_policy="W2 to W4 only, after scoring and optional paired route lock, then graph switch; action slots unmodified",
        vlm_slot_labels=SLOT_LABELS, vlm_slots=list(range(VLM_SLOTS)), action_slots=list(range(VLM_SLOTS,55)),
        floor_router_sha256=full.sbq.file_sha(args.run / "build/pi05/librouter_floor4.so"),
        post_success="D2 continues for reference routes; first success is absorbing; D1 stops at first success",
        residual_policy=dict(cross_steps=list(range(6)), camera_mae_threshold=0.10, state_max_threshold=0.35,
                             only_same_width=True, sequence_reset=True), native_action_shape=[10, 7],
    ))
    rows = []
    for initial_id in INITIAL_STATES:
        directory = args.out / f"i{initial_id}"
        prior = episode(args.out, runner, "D2", initial_id)
        result = episode(args.out, runner, "D1", initial_id, prior)
        for record in (prior, result):
            rows.append({key: value for key, value in record.items() if key != "query_results"}
                        | {"raw_episode": f"i{initial_id}/{record['arm']}/episode.json"})
        full.sbq.save(directory / "paired.json", dict(
            same_initial_simulator_state=True, same_per_query_noise=True, same_per_query_width_route=True,
            d1_success=result["success"], d2_success=prior["success"],
            d1_first_success_step=result["first_success_step"], d2_first_success_step=prior["first_success_step"],
        ))
    full.sbq.save(args.out / "episodes.json", rows)
    full.sbq.save(args.out / "graph-summary.json", dict(captures=runner.capture_total, replays=runner.replays))
