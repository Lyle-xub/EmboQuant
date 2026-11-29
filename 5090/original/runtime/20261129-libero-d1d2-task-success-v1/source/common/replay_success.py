"""Independently re-evaluate LIBERO success from saved controls with cameras disabled."""

import argparse
import hashlib
import json
from pathlib import Path
import random

import numpy as np


def digest(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def replay(suite, path, protocol):
    from libero.libero import get_libero_path
    from libero.libero.envs.env_wrapper import ControlEnv

    row = json.loads(path.read_text())
    task_id, init_id = row["task_id"], row["init_id"]
    seed = row.get("episode_seed", row.get("seed"))
    task = suite.get_task(task_id)
    random.seed(seed)
    np.random.seed(seed)
    with np.load(path.with_name("trajectory.npz"), allow_pickle=False) as archive:
        key = "applied_controls" if "applied_controls" in archive else "executed_actions"
        controls = archive[key]
    if controls.ndim != 2 or controls.shape[1] != 7 or not np.isfinite(controls).all():
        raise ValueError(f"Invalid controls in {path}")
    env = ControlEnv(bddl_file_name=str(Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file),
                     use_camera_obs=False, has_offscreen_renderer=False)
    try:
        env.seed(seed)
        env.reset()
        env.set_init_state(suite.get_task_init_states(task_id)[init_id])
        for _ in range(protocol["settle_steps"]):
            env.step(protocol["settle_action"])
        settled = digest(env.get_sim_state())
        first = None
        for step, control in enumerate(controls, start=1):
            env.step(control)
            if env.check_success():
                first = step
                break
    finally:
        env.close()
    episode_steps = row.get("first_success_step", row.get("simulator_steps", row.get("steps")))
    return dict(source=str(path), replayed_success=first is not None, first_success_step=first,
                reported_success=row["success"], reported_steps=episode_steps,
                matches=bool(row["success"] == (first is not None) and (first is None or first == episode_steps)),
                replay_settled_state_sha256=settled)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("attempt")
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    import libero.libero
    from libero.libero import benchmark, get_libero_path

    libero.libero._assets_path_cache = get_libero_path("assets")
    protocol = json.loads((args.run / "provenance/protocol.json").read_text())
    suite = benchmark.get_benchmark_dict()[protocol["suite"]](task_order_index=protocol["task_order_index"])
    rows = [replay(suite, path, protocol) for path in sorted((args.run / args.attempt).rglob("episode.json"))]
    if not rows:
        raise ValueError("No completed trajectories")
    with args.destination.open("x", encoding="utf-8") as stream:
        json.dump(dict(replay_count=len(rows), exact_success_and_step_matches=sum(row["matches"] for row in rows), rows=rows),
                  stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
