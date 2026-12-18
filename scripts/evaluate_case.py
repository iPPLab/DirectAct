"""Isolate simulator crashes and timeouts to one manifest entry."""

import _bootstrap
import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--request", required=True)
    p.add_argument("--result", required=True)
    a = p.parse_args()
    payload = json.loads(Path(a.request).read_text())
    try:
        if payload["benchmark"] == "libero":
            from evaluation.libero.runner import run
        else:
            from evaluation.robotwin.runner import run
        result = run(payload["case"], payload["options"])
        result["status"] = "complete"
    except Exception as exc:
        result = dict(status="error", error=f"{type(exc).__name__}: {exc}")
    result["case_id"] = payload["case"]["case_id"]
    path = Path(a.result)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2) + "\n")
    tmp.replace(path)


if __name__ == "__main__":
    main()
