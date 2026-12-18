import jax.numpy as jnp
from fastwam_tpu.models.action_dit import ActionPreState
from fastwam_tpu.models.joint_masked import JointMaskedFastWAM
from fastwam_tpu.models.mot import build_mot_attention_mask


class DirectAct(JointMaskedFastWAM):
    """Same parameter tree as training; cached all-mask, one-pass inference."""

    def infer_action(
        self,
        *,
        first_frame_latents,
        noise_action,
        context,
        context_mask,
        proprio=None,
        num_inference_steps=1,
        sigma_shift=None,
    ):
        if num_inference_steps != 1:
            raise ValueError("DirectAct uses one all-mask action prediction")
        if first_frame_latents.ndim != 5 or first_frame_latents.shape[2] != 1:
            raise ValueError("Only the current observation is allowed")
        if noise_action.ndim != 3 or noise_action.shape[0] != first_frame_latents.shape[0]:
            raise ValueError("Invalid action shape")
        if proprio is not None:
            context, context_mask = self.append_proprio(context, context_mask, proprio)
        batch, length, dim = noise_action.shape
        action = self.mot.action
        if dim != action.action_dim:
            raise ValueError("Action dimension mismatch")
        # The inherited policy supplies noise for the original flow interface.
        # DirectAct uses only its shape: no noise values or previous actions are consumed.
        tokens = jnp.broadcast_to(self.unknown_action_token(), (batch, length, action.hidden_dim))
        tokens = tokens.astype(action.dtype)
        t, t_mod = action.condition_embedder.embed_time(jnp.zeros((batch,), jnp.float32))
        text = action.condition_embedder.embed_text(context).astype(tokens.dtype)
        expanded = jnp.broadcast_to(context_mask[:, None], (batch, length, context.shape[1]))
        cos, sin = action.rope_tables(length)
        action_state = ActionPreState(tokens, t, t_mod, text, expanded, cos, sin)
        video = self.mot.video.pre_dit(
            first_frame_latents, jnp.zeros((batch,), jnp.float32), context, context_mask
        )
        sv = video.tokens.shape[1]
        mask = build_mot_attention_mask(sv, length, sv)
        cache = self.mot.prefill_video_cache(video, mask[:sv, :sv])
        hidden = self.mot.forward_action_with_video_cache(action_state, cache, mask, sv)
        return self.masked_output(hidden).astype(jnp.float32)
