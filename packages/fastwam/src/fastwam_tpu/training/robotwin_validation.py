"""Forward-only action errors; current observations, fixed windows and noise.

Retain the official frozen statistics for baseline comparability and disclose
that their original fitting included the held-out trajectories.
"""

import concurrent.futures
import hashlib
import json
import math
import time
import numpy as np


def fixed_plan(index, seed=42):
    from fastwam_tpu.data.loader import split_episodes
    from fastwam_tpu.data.pool import stable_seed

    train, validation = split_episodes(len(index), 0.01, seed)
    assert len(train) == 27225 and len(validation) == 275
    assert not set(train).intersection(validation)
    plan = []
    for i in sorted(validation):
        episode = int(index.episode_id[i])
        start = stable_seed(seed, "heldout-validation371", episode) % (int(index.n_frames[i]) - 1)
        plan.append(dict(index=int(i), episode_id=episode, task=index.task_key[i], window_start=int(start)))
    assert int((index.n_frames[train] - 1).sum()) == 6013555
    return plan, index.select(np.sort(train)).fingerprint, index.select(np.sort(validation)).fingerprint


def window_metrics(prediction, target, padding, example_mask):
    import jax
    import jax.numpy as jnp
    import optax

    assert prediction.shape == target.shape and target.shape[-2:] == (32, 14)
    error = jax.lax.stop_gradient(prediction.astype(jnp.float32) - target.astype(jnp.float32))
    weights = example_mask.astype(jnp.float32)
    result = {}
    for horizon in (32, 24):
        valid = ~padding[:, :horizon]
        denominator = jnp.maximum(valid.sum(-1) * 14, 1)
        delta = error[:, :horizon]
        for name, value in [
            ("mse", jnp.square(delta)),
            ("mae", jnp.abs(delta)),
            ("huber", optax.huber_loss(delta, jnp.zeros_like(delta), delta=1.0)),
        ]:
            per_window = jnp.where(valid[..., None], value, 0.0).sum((-2, -1)) / denominator
            result[f"action_{name}_h{horizon}"] = (per_window * weights).sum() / jnp.maximum(weights.sum(), 1)
    result["examples"] = weights.sum()
    return result


def load_local(config, host, hosts, devices):
    from fastwam_tpu.data import canvas, windows, twp
    from fastwam_tpu.data.normalize import load_official_stats
    from fastwam_tpu.data.pool import TwpIndex, open_filesystem
    from fastwam_tpu.data.text import build_text_source

    l3 = config.data.l3
    fs = open_filesystem(l3.prefix)
    index = TwpIndex(l3.prefix, fs)
    assert len(index) == 27500
    plan, train_fingerprint, validation_fingerprint = fixed_plan(index, config.seed)
    stats = load_official_stats(
        fs.cat_file(l3.stats_path.removeprefix("gs://")), source=l3.stats_path, expect_sha256=l3.stats_sha256
    )
    text = build_text_source(
        l3.text_mode, index=index, text_dir=l3.text_dir, fs=fs, expect_fingerprint=index.fingerprint
    )
    size = math.ceil(len(plan) / devices) * devices
    local_size = size // hosts
    columns = {role: index.camera_roles.index(role) for role, _ in canvas.TILES}

    def load(global_index):
        entry = plan[global_index] if global_index < len(plan) else plan[0]
        i, start = entry["index"], entry["window_start"]
        payload = fs.cat_file(index.path(i), start=0, end=int(index.payload_end[i]))
        episode = twp.Episode(payload, expect_id=entry["episode_id"])
        streams = {
            role: np.stack([canvas.decode_jpeg(episode.jpeg(start, column))])
            for role, column in columns.items()
        }
        image = canvas.compose_canvas(streams, source_color_order=l3.source_color_order)
        a_idx, padding = windows.action_indices(
            start, episode.n_frames, action_horizon=32, action_shift=l3.action_shift
        )
        action = np.empty((32, 14), np.float32)
        proprio = np.empty((14,), np.float32)
        stats.action.forward(episode.actions[a_idx], out=action)
        stats.proprio.forward(episode.actions[start], out=proprio)
        rng = np.random.default_rng(entry["episode_id"] * 1000003 + start + 373)
        return dict(
            video=np.transpose(image, (3, 0, 1, 2)),
            action=action,
            proprio=proprio,
            context=text.sidecar(entry["episode_id"]).astype(np.float32),
            context_mask=np.ones(128, bool),
            action_is_pad=padding,
            noise=rng.standard_normal((32, 14)).astype(np.float32),
            example_mask=np.bool_(global_index < len(plan)),
        )

    with concurrent.futures.ThreadPoolExecutor(4) as executor:
        rows = list(executor.map(load, range(host * local_size, (host + 1) * local_size)))
    data = {k: np.stack([row[k] for row in rows]) for k in rows[0]}
    metadata = dict(
        trajectories=275,
        windows=275,
        padded_batch=size,
        held_out=True,
        gradient_updates=0,
        train_fingerprint=train_fingerprint,
        validation_fingerprint=validation_fingerprint,
        fixed_windows=plan,
        noise_identity="episode_id/window_start deterministic NumPy seed",
        normalization="Original frozen FastWAM z-score/clip5; stats fitted on all27500 episodes",
        preprocessing_limitation="Validation trajectories excluded from training draws, but not historical statistics fitting",
        observations="Current image and current proprio only; no future images",
        reduction="Mean of per-window valid-time and physical14-channel means",
        weights="Native non-EMA parameters cast to BF16 as in exported deployment weights",
        inference_steps=10,
        horizon=32,
        executed_prefix=24,
        huber_delta=1.0,
    )
    metadata["plan_sha256"] = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    return data, metadata


def make_factory(spec):
    method = spec.get("method", "flow_matching")
    assert method in ("flow_matching", "meanflow", "directact", "endpoint_fm")
    inference_steps = 10 if method == "flow_matching" else 1

    def factory(*, graphdef, mesh, config, validation_encoder):
        import jax
        import jax.numpy as jnp
        from flax import nnx
        from jax.sharding import NamedSharding, PartitionSpec as P
        from fastwam_tpu.training.sharding import global_from_host_local
        from fastwam_tpu.training.checkpoint import allgather_min, broadcast_int
        from fastwam_tpu.data.pool import open_filesystem

        root = config.tpu.gcs.run_dir.rstrip("/") + "/" + config.tpu.run_name
        prefix = root.removeprefix("gs://") + "/validation"
        fs = open_filesystem(root)
        batch, metadata = None, None
        dtype = {"float32": jnp.float32, "bfloat16": jnp.bfloat16}[config.tpu.compute_dtype]

        def prepare():
            nonlocal batch, metadata
            data, error = None, None
            try:
                data, metadata = load_local(
                    config, jax.process_index(), jax.process_count(), jax.device_count()
                )
                metadata.update(method=method, inference_steps=inference_steps)
            except Exception as exc:
                error = repr(exc)
            if not allgather_min(int(error is None)):
                raise RuntimeError(f"Validation preparation failed: {error}")
            batch = {k: global_from_host_local(v, mesh) for k, v in data.items()}
            batch["latents"] = validation_encoder(batch.pop("video"))[:, :, :1]
            # Policy._draw_noise casts noise; context/proprio remain FP32.
            batch["noise"] = batch["noise"].astype(dtype)
            jax.block_until_ready(batch)
            if jax.process_index() == 0:
                fs.pipe_file(prefix + "/protocol.json", json.dumps(metadata, indent=2).encode())

        def evaluate(parameters, observation):
            deployment = jax.tree.map(lambda x: x.astype(jnp.bfloat16), parameters)
            model = nnx.merge(graphdef, deployment, copy=True)
            assert bool(getattr(model, "meanflow_enabled", False)) == (method == "meanflow")
            assert bool(getattr(model, "action_endpoint_only", False)) == (method == "endpoint_fm")
            prediction = model.infer_action(
                first_frame_latents=observation["latents"],
                noise_action=observation["noise"],
                context=observation["context"],
                context_mask=observation["context_mask"],
                proprio=observation["proprio"],
                num_inference_steps=inference_steps,
            )
            return window_metrics(
                prediction, observation["action"], observation["action_is_pad"], observation["example_mask"]
            )

        evaluate = jax.jit(evaluate, out_shardings=NamedSharding(mesh, P()))

        def observer(step, parameters):
            if step != 1 and step % spec["every"] and step != config.tpu.steps:
                return
            path = prefix + f"/step_{step:09d}.json"
            exists = int(fs.exists(path)) if jax.process_index() == 0 else 0
            if broadcast_int(exists):
                return
            started = time.monotonic()
            if batch is None:
                prepare()
            values = {k: float(v) for k, v in jax.block_until_ready(evaluate(parameters, batch)).items()}
            if not all(np.isfinite(v) for v in values.values()) or values["examples"] != 275:
                raise FloatingPointError(f"Invalid validation result: {values}")
            record = dict(
                step=step,
                **values,
                seconds=time.monotonic() - started,
                plan_sha256=metadata["plan_sha256"],
                held_out=True,
                gradient_updates=0,
                method=method,
                inference_steps=inference_steps,
                weights="Native parameters cast as BF16 deployment export; no EMA",
                preprocessing_limitation=metadata["preprocessing_limitation"],
            )
            if jax.process_index() == 0:
                raw = json.dumps(record, indent=2).encode()
                fs.pipe_file(path, raw)
                fs.pipe_file(prefix + "/latest.json", raw)
                print("[validation] " + json.dumps(record), flush=True)

        return observer

    factory.needs_validation_encoder = True
    return factory
