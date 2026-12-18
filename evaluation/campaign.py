"""Manifest-driven evaluation with crash isolation and resumable results."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def load_cases(experiment):
    benchmark = experiment["benchmark"]
    if benchmark == "libero":
        names = experiment["cohorts"]
        rows = []
        for cohort in names:
            path = ROOT / "evaluation/libero/protocols" / (cohort + ".json")
            for row in json.loads(path.read_text()):
                rows.append(dict(row, cohort=cohort, case_id=cohort + "/" + row["case_id"]))
        return rows
    rows = []
    for condition in experiment["conditions"]:
        path = ROOT / "evaluation/robotwin/protocols" / (condition + "66.json")
        rows.extend(r for r in json.loads(path.read_text()) if r["slot"] < experiment["episodes_per_task"])
    return rows


def atomic_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def summary(rows, output):
    groups = {}
    for case in rows:
        key = case.get("condition", case.get("cohort", "")) + "/" + case.get("suite", "full50")
        group = groups.setdefault(key, dict(expected=0, complete=0, success=0, errors=0))
        group["expected"] += 1
        path = output / "results" / (case["case_id"].replace("/", "--") + ".json")
        if not path.exists():
            continue
        result = json.loads(path.read_text())
        if result["status"] == "complete":
            group["complete"] += 1
            group["success"] += int(result["success"])
        else:
            group["errors"] += 1
    for group in groups.values():
        group["success_rate"] = group["success"] / group["complete"] if group["complete"] else None
        group["complete_cohort"] = group["complete"] == group["expected"]
    return groups


def run(experiment, recipe, options):
    from evaluation.transport import request

    info = request(options["server"], {"event": "info"})
    if info["identity"] != recipe["id"] or info["recipe"]["inference_steps"] != experiment["inference_steps"]:
        raise ValueError("Policy server identity/integration steps do not match this evaluation")
    cases = load_cases(experiment)
    if options.get("task"):
        cases = [c for c in cases if c.get("task", c.get("task_name")) == options["task"]]
    cases = cases[options["shard_index"] :: options["num_shards"]]
    if options.get("limit"):
        cases = cases[: options["limit"]]
    if not cases:
        raise ValueError("No matching cases")
    output = Path(options["output"]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    contract = dict(
        experiment=experiment, recipe=recipe, cases=cases, weight_fingerprint=info["weight_fingerprint"]
    )
    digest = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
    receipt = output / "protocol.json"
    if receipt.exists() and json.loads(receipt.read_text())["sha256"] != digest:
        raise ValueError("Output directory belongs to another checkpoint or protocol")
    atomic_json(receipt, dict(sha256=digest, experiment=experiment, checkpoint_id=recipe["id"]))
    (output / "results").mkdir(exist_ok=True)
    (output / "logs").mkdir(exist_ok=True)
    for case in cases:
        name = case["case_id"].replace("/", "--")
        result = output / "results" / (name + ".json")
        if result.exists():
            status = json.loads(result.read_text())["status"]
            if status == "complete" or not options.get("retry_errors"):
                continue
        args = dict(options, H=experiment["H"], K=experiment["execution_schedule"][0])
        job = output / "current.json"
        atomic_json(job, dict(case=case, benchmark=experiment["benchmark"], options=args))
        try:
            with (output / "logs" / (name + ".log")).open("w") as log:
                subprocess.run(
                    [
                        options["sim_python"],
                        str(ROOT / "scripts/evaluate_case.py"),
                        "--request",
                        str(job),
                        "--result",
                        str(result),
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                    timeout=options["timeout"],
                )
            if not result.exists():
                raise RuntimeError("Worker exited without a result")
        except (subprocess.SubprocessError, RuntimeError) as exc:
            atomic_json(result, dict(case_id=case["case_id"], status="error", error=str(exc)))
        state = summary(cases, output)
        atomic_json(output / "summary.json", state)
        print(json.dumps(dict(case_id=case["case_id"], progress=state)), flush=True)
    atomic_json(output / "summary.json", summary(cases, output))
