"""MeanFlow with normalized physical time and scaled time embeddings."""

from flax import nnx
import jax
import jax.numpy as jnp
from openpi.models import model as mb
from .endpoint_fm import EndpointFM


def interval_parameters(width=1024):
    """Only new MeanFlow parameters; never reinitialize a shared base tensor."""
    rng = nnx.Rngs(356)
    incoming = nnx.Linear(width, width, rngs=rng)
    outgoing = nnx.Linear(width, width, rngs=rng)
    outgoing.kernel.value = jnp.zeros_like(outgoing.kernel.value)
    outgoing.bias.value = jnp.zeros_like(outgoing.bias.value)
    return {
        "interval_mlp_in": nnx.state(incoming).to_pure_dict(),
        "interval_mlp_out": nnx.state(outgoing).to_pure_dict(),
    }


class MeanFlow(EndpointFM):
    uses_interval = True

    def embed_suffix(self, obs, noisy_actions, timestep):
        # Physical t stays normalized. Only the encoding argument is rescaled.
        return super().embed_suffix(obs, noisy_actions, timestep * self.meanflow_time_encoding_scale)

    def __init__(self, cfg, rngs):
        super().__init__(cfg, rngs)
        self.loss_power = cfg.meanflow_loss_power
        self.off_diagonal_probability = cfg.meanflow_off_diagonal_probability
        self.meanflow_time_encoding_scale = float(cfg.meanflow_time_encoding_scale)
        self.meanflow_interval_encoding_scale = float(cfg.meanflow_interval_encoding_scale)
        width = self.action_in_proj.out_features
        rng = nnx.Rngs(356)
        self.interval_mlp_in = nnx.Linear(width, width, rngs=rng)
        self.interval_mlp_out = nnx.Linear(width, width, rngs=rng)
        self.interval_mlp_out.kernel.value = jnp.zeros_like(self.interval_mlp_out.kernel.value)
        self.interval_mlp_out.bias.value = jnp.zeros_like(self.interval_mlp_out.bias.value)

    def compute_loss(self, rng, observation, actions, *, train=False):
        pre, nr, tr = jax.random.split(rng, 3)
        obs = mb.preprocess_observation(pre, observation, train=train)
        normal, mixture = jax.random.split(tr)
        b = actions.shape[0]
        pair = jax.nn.sigmoid(-0.4 + jax.random.normal(normal, (2, b)))
        r, t = jnp.minimum(pair[0], pair[1]), jnp.maximum(pair[0], pair[1])
        r = jnp.where(jax.random.bernoulli(mixture, self.off_diagonal_probability, (b,)), r, t)
        noise = jax.random.normal(nr, actions.shape)
        velocity = noise - actions.astype(jnp.float32)
        z = actions.astype(jnp.float32) + t[:, None, None] * velocity
        graph, parameters = nnx.split(self)

        def field(z, r, t):
            local = nnx.merge(graph, parameters)
            return local.velocity(obs, z, t, t - r)

        u, derivative = jax.jvp(field, (z, r, t), (velocity, jnp.zeros_like(r), jnp.ones_like(t)))
        target = jax.lax.stop_gradient(velocity - (t - r)[:, None, None] * derivative)
        error = jnp.square(u - target).mean((-2, -1))
        weight = jax.lax.stop_gradient((error + 1e-3) ** (-self.loss_power))
        return weight * error


def meanflow_diagnostics(model, rng, observation, actions):
    pre, nr, tr = jax.random.split(rng, 3)
    obs = mb.preprocess_observation(pre, observation, train=False)
    normal, mixture = jax.random.split(tr)
    b = actions.shape[0]
    pair = jax.nn.sigmoid(-0.4 + jax.random.normal(normal, (2, b)))
    r, t = jnp.minimum(pair[0], pair[1]), jnp.maximum(pair[0], pair[1])
    r = jnp.where(jax.random.bernoulli(mixture, model.off_diagonal_probability, (b,)), r, t)
    noise = jax.random.normal(nr, actions.shape)
    velocity = noise - actions.astype(jnp.float32)
    z = actions.astype(jnp.float32) + t[:, None, None] * velocity
    graph, parameters = nnx.split(model)

    def field(z, r, t):
        return nnx.merge(graph, parameters).velocity(obs, z, t, t - r)

    u, full = jax.jvp(field, (z, r, t), (velocity, jnp.zeros_like(r), jnp.ones_like(t)))
    _, temporal = jax.jvp(field, (z, r, t), (jnp.zeros_like(velocity), jnp.zeros_like(r), jnp.ones_like(t)))
    _, spatial = jax.jvp(field, (z, r, t), (velocity, jnp.zeros_like(r), jnp.zeros_like(t)))
    correction = (t - r)[:, None, None] * full
    target = jax.lax.stop_gradient(velocity - correction)
    error = jnp.square(u - target).mean((-2, -1))
    weight = (error + 1e-3) ** (-model.loss_power)
    rms = lambda x: jnp.sqrt(jnp.square(x).mean())
    return dict(
        meanflow_raw_mse=error.mean(),
        meanflow_adaptive_weight_mean=weight.mean(),
        meanflow_adaptive_weight_min=weight.min(),
        meanflow_adaptive_weight_max=weight.max(),
        meanflow_jvp_rms=rms(full),
        meanflow_temporal_jvp_rms=rms(temporal),
        meanflow_spatial_jvp_rms=rms(spatial),
        meanflow_correction_rms=rms(correction),
        meanflow_target_rms=rms(target),
        meanflow_offdiagonal=(r < t).mean(),
    )
