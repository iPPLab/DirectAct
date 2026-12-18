"""One frozen LIBERO episode, matching the evaluated reset and control convention."""

import hashlib
import random
import time

import numpy as np

from evaluation.libero.inputs import policy_input, simulator_action
from evaluation.transport import request


def rollout(env, case, infer, horizon, execution_steps, prepare=policy_input):
    env.seed(case["env_seed"])
    env.reset()
    obs = env.set_init_state(np.asarray(case["init_state"], dtype=np.float64))
    for _ in range(30):
        obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
    initial = {
        k: hashlib.sha256(np.ascontiguousarray(obs[k]).tobytes()).hexdigest()
        for k in (
            "agentview_image",
            "robot0_eye_in_hand_image",
            "robot0_eef_pos",
            "robot0_eef_quat",
            "robot0_gripper_qpos",
        )
    }
    limit = 700 if case["suite"] == "libero_10" else 400
    steps, done, latencies = 0, False, []
    while steps < limit and not done:
        start = time.perf_counter()
        chunk = np.asarray(infer(prepare(obs, case["instruction"])), dtype=np.float32)
        latencies.append(time.perf_counter() - start)
        if chunk.shape != (horizon, 7) or not np.isfinite(chunk).all():
            raise ValueError("Invalid policy action chunk")
        for action in chunk[: min(execution_steps, limit - steps)]:
            obs, _, done, _ = env.step(simulator_action(action).tolist())
            steps += 1
            if done:
                break
    return dict(
        success=bool(done),
        control_steps=steps,
        initial_observation=initial,
        inference_seconds=latencies,
        latency_scope="policy RPC including preprocessing",
        video_saved=False,
    )


def run(case, options):
    from pathlib import Path
    import torch
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    seed = case["env_seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    suite = benchmark.get_benchmark_dict()[case["suite"]]()
    task = suite.get_task(case["task_id"])
    if task.name != case["task_name"]:
        raise ValueError("Installed LIBERO task ordering differs from the manifest")
    bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=256, camera_widths=256)
    try:
        request(options["server"], {"event": "reset", "case_id": case["case_id"]})

        def infer(obs):
            return request(
                options["server"], {"event": "infer", "case_id": case["case_id"], "observation": obs}
            )["actions"]

        return rollout(env, case, infer, options["H"], options["K"])
    finally:
        env.close()
