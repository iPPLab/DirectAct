"""Dependency-free configuration and checkpoint discovery."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def records(root=ROOT):
    return json.loads((Path(root) / "configs/checkpoints.json").read_text())["checkpoints"]


def get(identity, root=ROOT):
    # A user-owned JSON config can change a recipe without copying Python modules.
    path = Path(identity)
    if path.is_file():
        return json.loads(path.read_text())
    matches = [r for r in records(root) if r["id"] == identity]
    if len(matches) != 1:
        raise KeyError(identity)
    record = matches[0]
    config = json.loads((Path(root) / record["config"]).read_text())
    return {**record, **config}


def checkpoint(recipe, override=None, root=ROOT):
    path = Path(override) if override else Path(root) / recipe["local_checkpoint"]
    if not path.is_dir():
        raise FileNotFoundError(f"Bind checkpoint weights first: {path}")
    return path


def execution_length(schedule, chunk_index):
    if not schedule or any(not isinstance(n, int) or n <= 0 for n in schedule):
        raise ValueError("Positive integer schedule required")
    return schedule[chunk_index % len(schedule)]
