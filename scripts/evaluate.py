"""Inspect a protocol, or run built-in isolated simulator workers against a policy server."""

import _bootstrap
import argparse
import importlib
import json
import sys
from directact_common.registry import ROOT, get


def main():
    p = argparse.ArgumentParser()
    p.add_argument("experiment")
    p.add_argument("--execution-steps", type=int)
    p.add_argument("--inference-steps", type=int)
    p.add_argument("--episodes-per-task", type=int)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--adapter", help="Optional custom module:function accepting (experiment, recipe)")
    p.add_argument("--server", default="http://127.0.0.1:8765")
    p.add_argument("--output")
    p.add_argument("--sim-python", default=sys.executable)
    p.add_argument("--robotwin-root")
    p.add_argument("--robotwin-client")
    p.add_argument("--task")
    p.add_argument("--limit", type=int, help="Run a diagnostic subset; does not count as a full evaluation")
    p.add_argument("--timeout", type=int, default=1800)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--retry-errors", action="store_true")
    a = p.parse_args()
    rows = json.loads((ROOT / "configs/evaluation.json").read_text())["experiments"]
    matches = [r for r in rows if r["id"] == a.experiment]
    if len(matches) != 1:
        p.error("Unknown experiment ID; inspect configs/evaluation.json")
    e = matches[0].copy()
    r = get(e["checkpoint_id"])
    if a.execution_steps is not None:
        if not 1 <= a.execution_steps <= e["H"]:
            p.error("Execution steps must be within the prediction horizon")
        e["execution_schedule"] = [a.execution_steps]
    if a.inference_steps is not None:
        if a.inference_steps < 1 or (r["method"] != "flow_matching" and a.inference_steps != 1):
            p.error("Only FlowMatching supports multiple integration steps")
        e["inference_steps"] = a.inference_steps
    if a.episodes_per_task is not None:
        if e["benchmark"] == "libero":
            p.error("LIBERO uses explicit state manifests; do not repeat states")
        if not 1 <= a.episodes_per_task <= 66:
            p.error("RoboTwin provides 66 archived episodes per task and condition")
        e["episodes_per_task"] = a.episodes_per_task
    r["inference_steps"] = e["inference_steps"]
    if not a.execute:
        print(json.dumps(dict(experiment=e, checkpoint=r), indent=2))
        return
    if e["benchmark"] == "franka":
        p.error("Automatic real-robot motion is not supported by this evaluator")
    if a.adapter:
        module, fn = a.adapter.split(":", 1)
        getattr(importlib.import_module(module), fn)(e, r)
        return
    if not a.output:
        p.error("--output is required")
    if e["benchmark"] == "robotwin" and not (a.robotwin_root and a.robotwin_client):
        p.error("RoboTwin requires --robotwin-root and --robotwin-client")
    if a.num_shards < 1 or not 0 <= a.shard_index < a.num_shards or a.timeout <= 0:
        p.error("Invalid worker partition or timeout")
    if a.limit is not None and a.limit < 1:
        p.error("--limit must be positive")
    from evaluation.campaign import run

    run(e, r, vars(a))


if __name__ == "__main__":
    main()
