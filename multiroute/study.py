"""Generate one of 60 study configs, or execute a single matched intervention."""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("flow_matching", "directact", "meanflow", "endpoint_fm")


def config(recipe, method, seed):
    if recipe not in range(1, 6) or method not in METHODS or seed not in (42, 43, 44):
        raise ValueError("Unknown recipe, model or training seed")
    base = json.loads((ROOT / "configs/robotwin" / (method + ".json")).read_text())
    name = f"multiroute_r{recipe}_{method}_s{seed}"
    # Keep the Fast-WAM architecture and objectives, never the full50 weight binding.
    base.update(
        id=name,
        seed=seed,
        training_step=6006,
        training_updates=6006,
        role="multiroute",
        checkpoint=f"checkpoints/multiroute/{name}",
        local_checkpoint=f"checkpoints/multiroute/{name}",
        validation=dict(enabled=False, trajectories=50, split="separate_clean_pairs"),
        study=dict(
            recipe=recipe,
            trajectories=2000,
            branch_fraction=0.5,
            decay_steps=12870,
            warmup_steps=643,
            learning_rate=1e-4,
            weight_decay=0.01,
            reference_windows=878002,
        ),
    )
    return base


def prefix_distances(prediction, route_a, route_b):
    """Compute rho and eta on normalized 24-step prefixes, excluding shared history."""
    import numpy as np

    p, a, b = (np.asarray(x[:24], dtype=np.float64) for x in (prediction, route_a, route_b))
    if any(x.shape != (24, 14) or not np.isfinite(x).all() for x in (p, a, b)):
        raise ValueError("Expected three finite normalized [24,14] prefixes")
    norm = np.linalg.norm
    gap = norm(a - b)
    if gap == 0:
        raise ValueError("Expert separation is zero")
    return norm(p - (a + b) / 2) / gap, min(norm(p - a), norm(p - b)) / gap


def rollout(env, policy, pair, *, intervention="original", first_steps=24):
    """Start at an already restored branch. env.step(qpos) -> (obs, done, success).

    pair holds the two matched native action sequences after the shared prefix.
    policy(obs) returns denormalized [32,14]. env owns the episode step limit.
    """
    import numpy as np

    if first_steps not in (3, 6, 12, 24) or intervention not in ("original", "A", "B", "M"):
        raise ValueError("Invalid intervention or first replanning interval")
    obs = env.observe()
    initial = None
    if intervention != "original":
        a, b = (np.asarray(seq[:first_steps], np.float32) for seq in pair)
        if a.shape != (first_steps, 14) or b.shape != a.shape:
            raise ValueError("Incomplete expert prefix")
        initial = {"A": a, "B": b, "M": (a + b) * np.float32(0.5)}[intervention]
    count = first_steps
    while True:
        chunk = initial if initial is not None else np.asarray(policy(obs))
        if chunk.shape != (count if initial is not None else 32, 14) or not np.isfinite(chunk).all():
            raise ValueError("Malformed action chunk")
        for action in chunk[:count]:
            obs, done, success = env.step(action)
            if done:
                return success
        initial, count = None, 24


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=int, required=True, choices=range(1, 6))
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--seed", type=int, required=True, choices=(42, 43, 44))
    print(json.dumps(config(**vars(parser.parse_args())), indent=2))
