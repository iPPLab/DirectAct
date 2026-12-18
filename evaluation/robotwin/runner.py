"""Strict replay through the pinned MIT-licensed FastWAM-JAX RoboTwin client.

The upstream client owns embodiment setup and the two-reset task lifecycle.
This adapter supplies frozen instructions, initial-observation checks and our policy.
Each invocation runs in a fresh subprocess, so hooks never affect another episode.
"""

from collections import deque
import functools
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image
from evaluation.transport import request


def compose_canvas(obs):
    def resize(name, size):
        array = np.asarray(obs["observation"][name]["rgb"], dtype=np.uint8)
        return np.asarray(Image.fromarray(array).resize(size, Image.Resampling.BILINEAR))

    return np.concatenate(
        [
            resize("head_camera", (320, 256)),
            np.concatenate([resize("left_camera", (160, 128)), resize("right_camera", (160, 128))], axis=1),
        ],
        axis=0,
    )


def check_initial(obs, case):
    expected = case.get("initial_observation")
    if not expected:
        raise ValueError("No archived observation signature; cannot certify paired replay")
    for name in ("canvas", "qpos"):
        value = np.ascontiguousarray(obs[name])
        ref = expected[name]
        if (
            list(value.shape) != ref["shape"]
            or str(value.dtype) != ref["dtype"]
            or hashlib.sha256(value.tobytes()).hexdigest() != ref["sha256"]
        ):
            raise ValueError(f"Initial {name} differs from the frozen baseline scene")


def run(case, options):
    source = Path(options["robotwin_client"]).resolve()
    proof = json.loads((Path(__file__).parent / "upstream.json").read_text())
    if hashlib.sha256(source.read_bytes()).hexdigest() != proof["client_sha256"]:
        raise ValueError("RoboTwin client differs from the pinned release; see evaluation/robotwin/README.md")
    os.chdir(options["robotwin_root"])
    sys.path.insert(0, str(Path.cwd()))
    sys.path.insert(0, str(Path.cwd() / "script"))
    spec = importlib.util.spec_from_file_location("directact_robotwin_client", source)
    client = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(client)
    from envs._base_task import Base_Task

    if case["scene_metadata"].get("clutter_bounds_version"):
        original = Base_Task.get_cluttered_table
        signature = inspect.signature(original)

        @functools.wraps(original)
        def clutter(self, *args, **kwargs):
            bound = signature.bind(self, *args, **kwargs)
            bound.apply_defaults()
            for key in ("xlim", "ylim", "zlim"):
                bound.arguments[key] = list(bound.arguments[key])
            return original(*bound.args, **bound.kwargs)

        Base_Task.get_cluttered_table = clutter
    original_init, original_instruction = Base_Task._init_task_env_, Base_Task.set_instruction

    def initialize(self, *args, **kwargs):
        if int(kwargs.get("seed", -1)) != case["actual_seed"]:
            raise ValueError("Simulator attempted to change the archived scene seed")
        return original_init(self, *args, **kwargs)

    Base_Task._init_task_env_ = initialize

    def instruction(self, instruction=None):
        return original_instruction(self, instruction=case["instruction"])

    Base_Task.set_instruction = instruction
    metadata = case["scene_metadata"].get("frozen_episode_info")
    if metadata is not None:

        def harvest(task):
            if case["task"] == "open_microwave":
                actual = {"{A}": f"{task.model_name}/base{task.model_id}", "{a}": "left"}
                if actual != metadata:
                    raise ValueError("Microwave identity differs from the reference")
                task.info["info"] = dict(metadata)
            elif case["task"] == "place_object_basket" and case["scene_metadata"].get(
                "audited_metadata_only"
            ):
                actual = {
                    "{A}": f"{task.object_name}/base{task.object_id}",
                    "{B}": f"{task.basket_name}/base{task.basket_id}",
                    "{a}": str(task.arm_tag),
                    "{b}": str(task.arm_tag.opposite),
                }
                if actual != metadata:
                    raise ValueError("Basket identity differs from the reference")
                task.info["info"] = dict(metadata)
            else:
                task.play_once()
            return dict(info=dict(metadata))

        client._harvest_episode_info = harvest
    # Disable videos without changing the shared simulator configuration file.
    yaml_load = client.yaml.load

    def load_yaml(stream, *args, **kwargs):
        value = yaml_load(stream, *args, **kwargs)
        if isinstance(value, dict) and "eval_video_log" in value:
            value["eval_video_log"] = False
        return value

    client.yaml = SimpleNamespace(**{**vars(client.yaml), "load": load_yaml})
    queue, latencies = deque(), []
    checked, count = False, 0

    def reset(*args):
        queue.clear()

    class ModelClient:
        def __init__(self, **kwargs):
            pass

        def call(self, func_name=None, obs=None):
            if func_name != "reset_model":
                raise ValueError("Unexpected upstream model request")
            reset()
            request(options["server"], dict(event="reset", case_id=case["case_id"]))

    def evaluate(task, model, observation):
        nonlocal checked, count
        if not queue:
            obs = dict(
                canvas=compose_canvas(observation),
                qpos=np.asarray(observation["joint_action"]["vector"], np.float32),
                instruction=case["instruction"],
            )
            if not checked:
                check_initial(obs, case)
                checked = True
            started = time.perf_counter()
            chunk = np.asarray(
                request(options["server"], dict(event="infer", case_id=case["case_id"], observation=obs))[
                    "actions"
                ],
                np.float32,
            )
            latencies.append(time.perf_counter() - started)
            if chunk.shape != (options["H"], 14) or not np.isfinite(chunk).all():
                raise ValueError("Invalid RoboTwin action chunk")
            queue.extend(chunk[: options["K"]])
        task.take_action(np.asarray(queue.popleft(), np.float32), action_type="qpos")
        count += 1

    methods = dict(
        get_model=lambda *args: None,
        eval=evaluate,
        reset_model=reset,
        should_request_observation=lambda: not queue,
    )
    client.ModelClient = ModelClient
    client.eval_function_decorator = lambda policy_name, model_name, **kwargs: methods[model_name]
    result = {}
    original_eval = client.eval_policy

    def evaluate_once(*args, **kwargs):
        value = original_eval(*args, **kwargs)
        result["success"] = bool(value[1])
        return value

    client.eval_policy = evaluate_once
    os.environ["TW_SKIP_OBS_IN_REPLAN"] = "1"
    client.main(
        dict(
            task_name=case["task"],
            task_config=case["task_config"],
            ckpt_setting="directact-release",
            policy_name="directact",
            instruction_type="unseen",
            port=0,
            seed=case["slot"],
            abs_seed=case["actual_seed"],
            no_expert_check=True,
            test_num=1,
        )
    )
    if not checked:
        raise ValueError("Episode completed without checking its initial observation")
    return dict(
        **result,
        control_steps=count,
        inference_seconds=latencies,
        latency_scope="policy RPC including text/vision preprocessing",
        video_saved=False,
        initial_observation_matched=True,
    )
