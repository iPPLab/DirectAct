"""Serial batch-one latency on saved observations, without transport or simulation."""

import argparse
import importlib
import json
from pathlib import Path
import time

import _bootstrap
from directact_common.registry import checkpoint, get


def fastwam_runner(policy, text, observation):
    import jax
    import jax.numpy as jnp
    from flax import nnx
    from fastwam_tpu.models.action_dit import ActionPreState
    from fastwam_tpu.models.directact import DirectAct
    from fastwam_tpu.models.mot import build_mot_attention_mask
    from fastwam_tpu.schedulers import flow_match

    model = policy.model
    latent = policy._encode(policy.vae, policy.canvas_to_tensor(observation["canvas"]))
    context = jnp.asarray(text(observation["instruction"]))[None]
    proprio = jnp.asarray(policy.normalize_proprio(observation["qpos"]))[None]
    context, cm = model.append_proprio(context, jnp.ones(context.shape[:2], bool), proprio)
    video = model.mot.video.pre_dit(latent, jnp.zeros((1,)), context, cm)
    n = video.tokens.shape[1]
    length = policy.action_horizon
    mask = build_mot_attention_mask(n, length, n)
    cache = model.mot.prefill_video_cache(video, mask[:n, :n])
    graph, params = nnx.split(model)
    steps = policy.num_inference_steps

    @jax.jit
    def expert(state, cache, mask, context, cm, noise):
        m = nnx.merge(graph, state)
        tower = m.mot.action
        if isinstance(m, DirectAct):
            tokens = jnp.broadcast_to(m.unknown_action_token(), (1, length, tower.hidden_dim))
            t, mod = tower.condition_embedder.embed_time(jnp.zeros((1,)))
            cond = tower.condition_embedder.embed_text(context).astype(tower.dtype)
            expanded = jnp.broadcast_to(cm[:, None], (1, length, context.shape[1]))
            pre = ActionPreState(
                tokens.astype(tower.dtype), t, mod, cond, expanded, *tower.rope_tables(length)
            )
            return m.masked_output(m.mot.forward_action_with_video_cache(pre, cache, mask, n)).astype(
                jnp.float32
            )
        cfg = m.config.action_scheduler
        ts, ds = flow_match.build_inference_schedule(steps, cfg.infer_shift, cfg.num_train_timesteps)
        interval = (
            jnp.full((1,), m.meanflow_interval_scale) if getattr(m, "meanflow_enabled", False) else None
        )
        x = noise
        for i in range(steps):
            t = m._action_condition_time(jnp.broadcast_to(ts[i], (1,)))
            pre = tower.pre_dit(x, t, context, cm, time_interval=interval)
            hidden = m.mot.forward_action_with_video_cache(pre, cache, mask, n)
            x = flow_match.step(tower.post_dit(hidden), ds[i], x)
        return x

    args = jax.block_until_ready((params, cache, mask, context, cm, policy.noise))
    return lambda: expert(*args)


def libero_runner(policy, observation, recipe):
    import jax
    import jax.numpy as jnp
    from flax import nnx
    from openpi.models import model as mb, pi0

    model = policy._model
    tx = policy._input_transform(dict(observation))
    obs = mb.Observation.from_dict(jax.tree.map(lambda x: jnp.asarray(x)[None], tx))
    obs = mb.preprocess_observation(None, obs, train=False)
    tokens, pm, ar = model.embed_prefix(obs)
    _, cache = model.PaliGemma.llm(
        [tokens, None], mask=pi0.make_attn_mask(pm, ar), positions=jnp.cumsum(pm, 1) - 1
    )
    graph, state = nnx.split(model)
    method = recipe["method"]

    @jax.jit
    def expert(state, obs, pm, cache, key):
        m = nnx.merge(graph, state)
        x = jax.random.normal(key, (1, m.action_horizon, m.action_dim))

        def predict(x, t):
            suffix, sm, sa, cond = m.embed_suffix(obs, x, jnp.broadcast_to(t, (1,)))
            if method == "meanflow":
                h = pi0.posemb_sincos(
                    jnp.full((1,), m.meanflow_interval_encoding_scale),
                    m.action_in_proj.out_features,
                    min_period=4e-3,
                    max_period=4.0,
                )
                cond += m.interval_mlp_out(nnx.swish(m.interval_mlp_in(h)))
            prefix = jnp.broadcast_to(pm[:, None, :], (1, suffix.shape[1], pm.shape[1]))
            mask = jnp.concatenate([prefix, pi0.make_attn_mask(sm, sa)], -1)
            pos = jnp.sum(pm, -1)[:, None] + jnp.cumsum(sm, -1) - 1
            (_, out), _ = m.PaliGemma.llm(
                [None, suffix], mask=mask, positions=pos, kv_cache=cache, adarms_cond=[None, cond]
            )
            return m.action_out_proj(out[:, -m.action_horizon :])

        if method == "directact":
            return predict(jnp.zeros_like(x), 0.0)
        if method != "flow_matching":
            return x - predict(x, 1.0).astype(jnp.float32)
        dt = -1.0 / recipe["inference_steps"]

        def step(carry):
            x, t = carry
            return x + dt * predict(x, t), t + dt

        return jax.lax.while_loop(lambda c: c[1] >= -dt / 2, step, (x, 1.0))[0]

    args = jax.block_until_ready((state, obs, pm, cache, jax.random.key(42)))
    return lambda: expert(*args)


def prepare(a, parser):
    import numpy as np
    from serve_policy import make_policy

    recipe = get(a.identity)
    if recipe["benchmark"] not in ("robotwin", "libero") or not a.input or not a.stats:
        parser.error("Supply a RoboTwin or LIBERO identity, --input and --stats")
    with np.load(a.input, allow_pickle=False) as payload:
        obs = {k: v.item() if v.ndim == 0 else v for k, v in payload.items()}
    reset, infer, policy, text = make_policy(a, recipe, checkpoint(recipe, a.checkpoint).resolve(), parser)
    reset()
    if a.scope == "full_policy":
        return lambda: infer(dict(obs))
    if recipe["benchmark"] == "robotwin":
        return fastwam_runner(policy, text, obs)
    return libero_runner(policy, obs, recipe)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--factory", help="Custom module:function returning a zero-argument callable")
    source.add_argument("--identity", help="RoboTwin or LIBERO recipe ID")
    for option in ("input", "checkpoint", "stats", "tokenizer", "native-config", "vae", "text-model"):
        p.add_argument("--" + option)
    p.add_argument("--scope", required=True, choices=["full_policy", "isolated_cached_action_expert"])
    p.add_argument("--calls", type=int, default=10000)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    if min(a.calls, a.warmup) < 1:
        p.error("Positive warmup and sample counts required")
    import jax
    import numpy as np

    if a.factory:
        module, name = a.factory.split(":", 1)
        call = getattr(importlib.import_module(module), name)()
    else:
        call = prepare(a, p)
    for _ in range(a.warmup):
        result = jax.block_until_ready(call())
    if a.identity and not np.isfinite(np.asarray(result)).all():
        raise ValueError("Non-finite warmup output")
    samples = []
    for _ in range(a.calls):
        t = time.perf_counter_ns()
        jax.block_until_ready(call())
        samples.append((time.perf_counter_ns() - t) / 1e6)
    report = dict(
        identity=a.identity,
        scope=a.scope,
        calls=a.calls,
        warmup=a.warmup,
        device=jax.devices()[0].device_kind,
        batch_size=1,
        mean_ms=float(np.mean(samples)),
        median_ms=float(np.median(samples)),
        p95_ms=float(np.percentile(samples, 95)),
        compilation_excluded=True,
    )
    Path(a.output).write_text(json.dumps(dict(**report, samples_ms=samples), indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
