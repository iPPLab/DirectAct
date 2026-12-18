"""Single-endpoint velocity regression; actions equal noise minus velocity."""

from flax import nnx
import jax
import jax.numpy as jnp
import optax
from openpi.models import pi0, model as mb


class EndpointFM(pi0.Pi0):
    uses_interval = False

    def __init__(self, cfg, rngs):
        super().__init__(cfg, rngs)
        self.loss_kind = cfg.loss_kind

    def velocity(self, obs, noisy, t, interval=None):
        assert noisy.shape[-2:] == (self.action_horizon, self.action_dim) and obs.state.shape[-1] == 8
        prefix, pm, pa = self.embed_prefix(obs)
        suffix, sm, sa, cond = self.embed_suffix(obs, noisy, t)
        if interval is not None:
            h = pi0.posemb_sincos(
                interval * self.meanflow_interval_encoding_scale,
                self.action_in_proj.out_features,
                min_period=4e-3,
                max_period=4.0,
            )
            h = nnx.swish(self.interval_mlp_in(h))
            h = self.interval_mlp_out(h)
            cond = cond + h
        mask = jnp.concatenate([pm, sm], 1)
        ar = jnp.concatenate([pa, sa], 0)
        (_, out), _ = self.PaliGemma.llm(
            [prefix, suffix],
            mask=pi0.make_attn_mask(mask, ar),
            positions=jnp.cumsum(mask, 1) - 1,
            adarms_cond=[None, cond],
        )
        return self.action_out_proj(out[:, -self.action_horizon :]).astype(jnp.float32)

    def compute_loss(self, rng, observation, actions, *, train=False):
        pre, nr, _ = jax.random.split(rng, 3)
        obs = mb.preprocess_observation(pre, observation, train=train)
        noise = jax.random.normal(nr, actions.shape)
        predicted = self.velocity(obs, noise, jnp.ones(actions.shape[:-2], jnp.float32))
        target = noise - actions.astype(jnp.float32)
        if self.loss_kind == "huber":
            return optax.huber_loss(predicted, target, delta=1.0).mean(-1)
        return jnp.square(predicted - target).mean(-1)

    def sample_actions(self, rng, observation, *, num_steps=1, noise=None):
        assert num_steps == 1, "Endpoint/MeanFlow checkpoints use a single registered inference step"
        obs = mb.preprocess_observation(None, observation, train=False)
        if noise is None:
            noise = jax.random.normal(rng, (obs.state.shape[0], self.action_horizon, self.action_dim))
        assert noise.shape == (obs.state.shape[0], self.action_horizon, self.action_dim)
        t = jnp.ones((obs.state.shape[0],), jnp.float32)
        interval = t if self.uses_interval else None
        return noise.astype(jnp.float32) - self.velocity(obs, noise, t, interval)
