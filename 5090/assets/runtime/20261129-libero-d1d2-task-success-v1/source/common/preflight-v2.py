"""Verify actual LIBERO initial states and headless rendering on Xubo."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import sys

import numpy as np


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def sample(suite, protocol, task_id, init_ids):
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    task = suite.get_task(task_id)
    states = suite.get_task_init_states(task_id)
    bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    records = []
    for init_id in init_ids:
        seed = protocol["episode_seed_base"] + task_id*1000 + init_id
        random.seed(seed)
        np.random.seed(seed)
        env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=256, camera_widths=256)
        try:
            env.seed(seed)
            env.reset()
            env.set_init_state(states[init_id])
            for _ in range(protocol["settle_steps"]):
                obs, _, _, _ = env.step(protocol["settle_action"])
            require_images = (obs["agentview_image"], obs["robot0_eye_in_hand_image"])
            if any(image.shape != (256, 256, 3) or not image.any() for image in require_images):
                raise ValueError("Simulator did not render both cameras")
            if env.check_success():
                raise ValueError(f"Task {task_id} starts in a successful state")
            records.append(dict(init_id=init_id, seed=seed, init_sha256=digest(states[init_id]),
                                sim_post_settle_sha256=digest(env.get_sim_state()),
                                front_sha256=digest(require_images[0][::-1, ::-1]),
                                wrist_sha256=digest(require_images[1][::-1, ::-1]),
                                success_before_policy=False))
        finally:
            env.close()
    return dict(task_id=task_id, task=task.language, bddl_sha256=hashlib.sha256(bddl.read_bytes()).hexdigest(),
                initial_states=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    protocol = json.loads((args.run / "provenance/protocol.json").read_text())
    import mujoco
    import torch
    import libero.libero
    from libero.libero import benchmark, get_libero_path

    assets = get_libero_path("assets")
    if not (Path(assets) / "scenes").is_dir():
        raise FileNotFoundError(assets)
    libero.libero._assets_path_cache = assets
    suite = benchmark.get_benchmark_dict()[protocol["suite"]](task_order_index=protocol["task_order_index"])
    tasks = [sample(suite, protocol, task_id, protocol["init_ids"]) for task_id in protocol["task_ids"]]
    print(json.dumps(dict(status="PASS", python=sys.version, torch=torch.__version__, mujoco=mujoco.__version__,
                          assets=assets, tasks=tasks), indent=2))


if __name__ == "__main__":
    main()
