"""Joint WAM training with the original video objective and masked continuous actions.

Both towers and proprio remain trainable. Initial weights must come from the
original non-robot-trained tower initializers, not a trained policy checkpoint.
"""

import jax
import jax.numpy as jnp
import optax
from flax import nnx

from fastwam_tpu.models.action_dit import ActionPreState
from fastwam_tpu.models.fastwam import FastWAM
from fastwam_tpu.models.masking import masked_mean, sample_mask
from fastwam_tpu.schedulers import flow_match


class JointMaskedFastWAM(FastWAM):
    def __init__(
        self,
        original,
        *,
        rngs,
        full_mask_probability=0.2,
        action_input_mode="learned_mask",
        loss_kind="huber",
    ):
        if not 0 <= full_mask_probability <= 1:
            raise ValueError("Invalid full-mask mixture probability")
        if action_input_mode not in ("learned_mask", "zero"):
            raise ValueError("Unknown action input mode")
        self.config = original.config
        self.tokens_per_frame = original.tokens_per_frame
        self.mot = original.mot
        self.proprio_encoder = original.proprio_encoder
        self.full_mask_probability = full_mask_probability
        self.action_input_mode = action_input_mode
        if loss_kind not in ("huber", "mse"):
            raise ValueError("Expected huber or mse loss")
        self.loss_kind = loss_kind
        action = self.mot.action
        # Consume the same RNG key in both arms, so the output head has identical
        # initial values. The zero-input arm has no mask parameter/optimizer state.
        mask_init = jax.random.normal(rngs.params(), (action.hidden_dim,)) * 0.02
        self.mask_embedding = nnx.Param(mask_init) if action_input_mode == "learned_mask" else None
        action.proj_out = None
        self.masked_output = nnx.Linear(action.hidden_dim, action.action_dim, dtype=action.dtype, rngs=rngs)

    def unknown_action_token(self):
        """Content placeholder only; the existing action RoPE is unchanged."""
        if self.action_input_mode == "zero":
            return jnp.zeros((self.mot.action.hidden_dim,), dtype=jnp.float32)
        return self.mask_embedding[...]

    def predict_masked(self, latents, values, masked, t_video, context, context_mask):
        """Unknown actions are erased before projection; video cannot read action tokens."""
        action = self.mot.action
        tokens = action.action_encoder(jnp.where(masked[..., None], 0, values))
        tokens = jnp.where(masked[..., None], self.unknown_action_token(), tokens).astype(action.dtype)
        batch, length = masked.shape
        t, t_mod = action.condition_embedder.embed_time(jnp.zeros((batch,), jnp.float32))
        text = action.condition_embedder.embed_text(context).astype(tokens.dtype)
        expanded = jnp.broadcast_to(context_mask[:, None], (batch, length, context.shape[1]))
        cos, sin = action.rope_tables(length)
        action_state = ActionPreState(tokens, t, t_mod, text, expanded, cos, sin)
        video_state = self.mot.video.pre_dit(latents, t_video, context, context_mask)
        video_tokens, action_tokens = self.mot(
            video_state, action_state, self.attention_mask(video_state, action_state)
        )
        return (
            self.mot.video.post_dit(video_tokens, video_state.t, video_state.grid),
            self.masked_output(action_tokens).astype(jnp.float32),
        )

    def training_loss(self, batch, rngs, *, copy_lengths=None):
        if copy_lengths not in (None, (32,), (batch["action"].shape[1],)):
            raise ValueError("Joint masked actions require one chunk, without flow-time copies")
        inputs = self.build_inputs(batch)
        key = rngs.noise() if isinstance(rngs, nnx.Rngs) else rngs
        key_tv, key_mask, key_nv, _ = jax.random.split(key, 4)
        scheduler = self.config.video_scheduler
        t_video = flow_match.sample_training_t(
            key_tv, inputs.latents.shape[0], scheduler.train_shift, scheduler.num_train_timesteps
        )
        noise = jax.random.normal(key_nv, inputs.latents.shape, inputs.latents.dtype)
        noised = flow_match.add_noise(inputs.latents, noise, t_video, scheduler.num_train_timesteps)
        noised = noised.at[:, :, :1].set(inputs.latents[:, :, :1])
        valid = (
            jnp.ones(inputs.action.shape[:2], bool) if inputs.action_is_pad is None else ~inputs.action_is_pad
        )
        masked = sample_mask(key_mask, valid, self.full_mask_probability)
        pred_video, pred_action = self.predict_masked(
            noised, inputs.action, masked | ~valid, t_video, inputs.context, inputs.context_mask
        )
        target = flow_match.training_target(inputs.latents, noise)
        loss_video = jnp.mean(
            self._video_loss_per_sample(pred_video[:, :, 1:], target[:, :, 1:], inputs.image_is_pad)
            * flow_match.training_weight(t_video, scheduler.num_train_timesteps, scheduler.train_shift)
        )
        error = (
            optax.huber_loss(pred_action, inputs.action)
            if self.loss_kind == "huber"
            else jnp.square(pred_action - inputs.action)
        )
        loss_action = masked_mean(error.mean(-1), masked)
        return loss_video + loss_action, dict(
            loss_video=loss_video,
            loss_action=loss_action,
            t_video=t_video,
            t_action=jnp.zeros_like(t_video),
            mask_fraction=masked.sum() / jnp.maximum(valid.sum(), 1),
        )
