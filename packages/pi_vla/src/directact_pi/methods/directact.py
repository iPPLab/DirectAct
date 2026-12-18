"""One forward pass with zero projected action content."""

import jax
import jax.numpy as jnp
import optax
from openpi.models import pi0, model as mb
from .flow_matching import FlowMatching


class DirectAct(FlowMatching):
    def __init__(self, cfg, rngs):
        super().__init__(cfg, rngs)
        self.loss_kind = cfg.loss_kind

    def embed_suffix(self, obs, noisy_actions, timestep):
        tokens, mask, ar, cond = super().embed_suffix(
            obs, jnp.zeros_like(noisy_actions), jnp.zeros_like(timestep)
        )
        return jnp.zeros_like(tokens), mask, ar, cond

    def predict(self, observation):
        pre, pm, pa = self.embed_prefix(observation)
        b = observation.state.shape[0]
        suffix, sm, sa, cond = self.embed_suffix(
            observation, jnp.zeros((b, self.action_horizon, self.action_dim)), jnp.zeros((b,))
        )
        mask = jnp.concatenate([pm, sm], 1)
        ar = jnp.concatenate([pa, sa], 0)
        (_, out), _ = self.PaliGemma.llm(
            [pre, suffix],
            mask=pi0.make_attn_mask(mask, ar),
            positions=jnp.cumsum(mask, 1) - 1,
            adarms_cond=[None, cond],
        )
        return self.action_out_proj(out[:, -self.action_horizon :])

    def compute_loss(self, rng, observation, actions, *, train=False):
        # Preserve the augmentation RNG split; average over physical action dimensions.
        assert (
            actions.shape[-2:] == (self.action_horizon, self.action_dim) and observation.state.shape[-1] == 8
        )
        pre_rng, _, _ = jax.random.split(rng, 3)
        obs = mb.preprocess_observation(pre_rng, observation, train=train)
        prediction = self.predict(obs)
        if self.loss_kind == "mse":
            return jnp.square(prediction.astype(jnp.float32) - actions.astype(jnp.float32)).mean(-1)
        return optax.huber_loss(prediction, actions, delta=1.0).mean(-1)

    def sample_actions(self, rng, observation, *, num_steps=1, noise=None):
        assert observation.state.shape[-1] == 8
        if noise is not None:
            assert noise.shape[-2:] == (self.action_horizon, self.action_dim)
        return self.predict(mb.preprocess_observation(None, observation, train=False))
