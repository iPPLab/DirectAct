"""Inspect or train a method using a registry ID or a custom JSON config."""

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401 - initialize local package paths
from directact_common.registry import get


def load_native(native, recipe):
    """Keep the benchmark seed fixed and propagate the selected study seed."""
    from fastwam_tpu import load_config

    overrides = None
    if recipe.get("role") == "multiroute":
        from multiroute.study import config as study_config

        if recipe != study_config(recipe["study"]["recipe"], recipe["method"], recipe["seed"]):
            raise ValueError("The study configuration differs from its declared recipe")
        overrides = [f"seed={recipe['seed']}"]
    return load_config(native, configs_dir=native.parent, overrides=overrides)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("identity", help="Registry ID or JSON configuration path")
    parser.add_argument("--native-config", help="Fast-WAM template or resolved YAML. Omit --execute for offline validation")
    parser.add_argument("--runtime", help="VLA runtime JSON with asset and hardware bindings")
    parser.add_argument("--multiroute-root", help="Local study data directory on each worker")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    recipe = get(args.identity)
    if not args.execute and not args.native_config:
        print(json.dumps(recipe, indent=2))
        return
    study = recipe.get("role") == "multiroute"
    if args.execute and study != bool(args.multiroute_root):
        parser.error("A multi-route recipe and --multiroute-root must be used together")
    if recipe["model"] != "fastwam":
        if args.native_config:
            parser.error("--native-config applies only to Fast-WAM")
        if not args.runtime:
            parser.error("--runtime is required for the VLA backend")
        from directact_pi.training import run

        with open(args.runtime) as stream:
            run(recipe, json.load(stream))
        return
    if not args.native_config:
        parser.error("--native-config is required for FastWAM")
    native = Path(args.native_config).resolve()
    cfg = load_native(native, recipe)
    if cfg.tpu.global_batch_size != recipe["training_batch"] or cfg.tpu.steps != recipe["training_updates"]:
        raise ValueError("Effective batch/update count differs between recipe and native config")
    if cfg.model.action_dit_config.action_dim != recipe["action_dim"]:
        raise ValueError("Action dimension mismatch")
    if cfg.seed != recipe["seed"]:
        raise ValueError("Training seed differs between recipe and native config")
    if cfg.tpu.masked_spec:
        raise ValueError("Use method configuration rather than historical masked_spec routing")
    if study:
        spec = recipe["study"]
        if (
            cfg.data.benchmark != "robotwin"
            or cfg.tpu.decay_steps != spec["decay_steps"]
            or cfg.learning_rate != spec["learning_rate"]
            or cfg.weight_decay != spec["weight_decay"]
        ):
            parser.error("Check the multi-route dataset and optimizer settings")

    if not args.execute:
        print(json.dumps(recipe, indent=2))
        return

    import jax
    from fastwam_tpu.training.train import train
    from fastwam_tpu.models.factory import builder

    from directact_common.storage import require_same_region

    require_same_region([f"gs://{cfg.tpu.gcs.region_bucket}/"], cfg.tpu.zone.rsplit("-", 1)[0])
    factory = None
    if study:
        from multiroute.data import Dataset

        def factory(prefix, **kwargs):
            return Dataset(args.multiroute_root, spec["recipe"], **kwargs)

    if cfg.tpu.multihost:
        jax.distributed.initialize()
    diagnostics = None
    validation = recipe.get("validation", {})
    if validation.get("enabled", False):
        if recipe["benchmark"] != "robotwin":
            raise ValueError("The supplied validation observer is RoboTwin-specific")
        from fastwam_tpu.training.robotwin_validation import make_factory

        if cfg.data.train.val_set_proportion != validation["trajectory_fraction"]:
            raise ValueError("Validation split differs between recipe and native config")
        diagnostics = make_factory(dict(method=recipe["method"], every=validation["every"]))
    train(cfg, model_builder=builder(recipe), diagnostic_factory=diagnostics, dataset_factory=factory)


if __name__ == "__main__":
    main()
