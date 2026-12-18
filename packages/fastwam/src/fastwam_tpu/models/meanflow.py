"""MeanFlow: normalized time JVP; native video objective; no classifier-free guidance."""
import jax
import jax.numpy as jnp
from flax import nnx
from .wan.embeddings import TimestepEmbedding
from ..schedulers import flow_match


def enable(model, seed=223, *, interval_scale=1000.0, loss_power=1.0, time_scale=1000.0):
    """Add zero-output interval conditioning without changing common initial tensors."""
    action = model.mot.action
    ref = action.condition_embedder.time_embedder.linear_1.kernel[...]
    action.interval_embedder = TimestepEmbedding(rngs=nnx.Rngs(seed),
        in_features=ref.shape[0], hidden_dim=ref.shape[1], param_dtype=ref.dtype)
    last = action.interval_embedder.linear_2
    last.kernel[...] = jnp.zeros_like(last.kernel[...])
    last.bias[...] = jnp.zeros_like(last.bias[...])
    model.meanflow_enabled = True
    if interval_scale not in (1.0, 1000.0) or time_scale not in (1.0, 1000.0) or loss_power not in (0.5, 1.0):
        raise ValueError('Unsupported MeanFlow time scale or loss power')
    model.meanflow_interval_scale = float(interval_scale)
    model.meanflow_time_scale = float(time_scale)
    model.meanflow_loss_power = float(loss_power)
    return model


def sample_times(key, batch_size):
    normal_key, mixture_key = jax.random.split(key)
    pair = jax.nn.sigmoid(-0.4 + jax.random.normal(normal_key, (2, batch_size)))
    r, t = jnp.minimum(pair[0], pair[1]), jnp.maximum(pair[0], pair[1])
    r = jnp.where(jax.random.bernoulli(mixture_key, 0.25, (batch_size,)), r, t)
    return r, t


def velocity_target(fn, z, r, t, velocity):
    u, derivative, aux = jax.jvp(fn, (z, r, t),
        (velocity, jnp.zeros_like(r), jnp.ones_like(t)), has_aux=True)
    target = jax.lax.stop_gradient(velocity - (t-r)[:, None, None] * derivative)
    return u, target, aux, derivative


def training_loss(model, batch, rngs, *, noise=None, timesteps=None):
    inputs = model.build_inputs(batch)
    b = inputs.action.shape[0]
    vc = model.config.video_scheduler
    ac = model.config.action_scheduler
    key = rngs.noise() if isinstance(rngs, nnx.Rngs) else rngs
    ktv, kta, knv, kna = jax.random.split(key, 4)
    if timesteps is None:
        tv = flow_match.sample_training_t(ktv, b, vc.train_shift, vc.num_train_timesteps)
        r, t = sample_times(kta, b)
    else:
        tv, r, t = timesteps
    if noise is None:
        nv = jax.random.normal(knv, inputs.latents.shape, inputs.latents.dtype)
        na = jax.random.normal(kna, inputs.action.shape, inputs.action.dtype)
    else:
        nv, na = noise
    noisy_video = flow_match.add_noise(inputs.latents, nv, tv, vc.num_train_timesteps)
    noisy_video = noisy_video.at[:, :, 0:1].set(inputs.latents[:, :, 0:1])
    video_target = flow_match.training_target(inputs.latents, nv)
    clean = inputs.action.astype(jnp.float32)
    velocity = na.astype(jnp.float32) - clean
    z = clean + t[:, None, None] * velocity

    # Rebuild NNX graph nodes at the JVP trace level. Capturing the outer model
    # directly breaks nnx.scan/remat under the native jitted parameter gradient.
    graph, parameters = nnx.split(model)
    def fn(z, r, t):
        local_model = nnx.merge(graph, parameters, copy=True)
        pv, pa = local_model.predict(noisy_video, z.astype(inputs.action.dtype), tv,
            t * getattr(model, 'meanflow_time_scale', ac.num_train_timesteps), inputs.context, inputs.context_mask,
            time_interval=(t-r) * getattr(model, 'meanflow_interval_scale', ac.num_train_timesteps))
        return pa.astype(jnp.float32), pv

    u, target, pv, derivative = velocity_target(fn, z, r, t, velocity)
    error = model._action_loss_per_sample(u, target, inputs.action_is_pad)
    # The exponent is the sole objective change in the p=0.5 ablation.
    power = getattr(model, 'meanflow_loss_power', 1.0)
    weight = jax.lax.stop_gradient((error + 1e-3) ** (-power))
    la = jnp.mean(weight * error)
    lv = jnp.mean(model._video_loss_per_sample(pv[:, :, 1:], video_target[:, :, 1:],
        inputs.image_is_pad) * flow_match.training_weight(tv, vc.num_train_timesteps, vc.train_shift))
    la = la * model.config.loss.lambda_action
    lv = lv * model.config.loss.lambda_video
    return la + lv, dict(loss_action=la, loss_video=lv, loss_action_raw=jnp.mean(error),
        meanflow_jvp_rms=jnp.sqrt(jnp.mean(derivative**2)),
        meanflow_offdiagonal=jnp.mean(r < t), t_video=tv,
        t_action=t*getattr(model, 'meanflow_time_scale', ac.num_train_timesteps))
