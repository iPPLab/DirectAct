"""CPU reduced-model loss/gradient/inference and Orbax round-trip checks.

This does not validate full pretrained tensors, accelerator sharding or a simulator.
"""

import _bootstrap
import argparse
import dataclasses
import json
from pathlib import Path
import re
import tempfile

import jax
import jax.numpy as jnp
import numpy as np
import optax
import orbax.checkpoint as ocp
from flax import nnx
from directact_common.registry import ROOT, get


def check_model(model, loss_fn, infer_fn):
    graph, params = nnx.split(model)

    def loss(p):
        return loss_fn(nnx.merge(graph, p))

    print("Checking finite loss and gradients...", flush=True)
    value_and_grad = jax.jit(jax.value_and_grad(loss))
    value, grad = value_and_grad(params)
    if not np.isfinite(float(value)) or not all(np.isfinite(v).all() for v in jax.tree.leaves(grad)):
        raise ValueError("Nonfinite loss or gradient")
    tx = optax.adamw(1e-4)
    update = jax.jit(tx.update)
    updates, optimizer = update(grad, tx.init(params), params)
    trained = optax.apply_updates(params, updates)
    state = dict(
        params=nnx.to_pure_dict(trained) if hasattr(nnx, "to_pure_dict") else trained.to_pure_dict(),
        optimizer=optimizer,
        rng=jax.random.key_data(jax.random.key(42)),
        step=np.array(1),
    )
    with tempfile.TemporaryDirectory(prefix="directact-roundtrip-") as temp:
        print("Checking checkpoint round-trip...", flush=True)
        with ocp.StandardCheckpointer() as checkpointer:
            checkpointer.save(Path(temp) / "step1", state)
            checkpointer.wait_until_finished()
            restored = checkpointer.restore(Path(temp) / "step1", target=state)
        for before, after in zip(jax.tree.leaves(state), jax.tree.leaves(restored), strict=True):
            np.testing.assert_array_equal(before, after)
        resumed = nnx.state(nnx.merge(graph, trained))
        if hasattr(nnx, "replace_by_pure_dict"):
            nnx.replace_by_pure_dict(resumed, restored["params"])
        else:
            resumed.replace_by_pure_dict(restored["params"])
        a = infer_fn(nnx.merge(graph, trained))
        b = infer_fn(nnx.merge(graph, resumed))
        np.testing.assert_array_equal(a, b)
        _, g1 = value_and_grad(trained)
        _, g2 = value_and_grad(resumed)
        u1, o1 = update(g1, optimizer, trained)
        u2, o2 = update(g2, restored["optimizer"], resumed)
        for before, after in zip(jax.tree.leaves((u1, o1)), jax.tree.leaves((u2, o2)), strict=True):
            np.testing.assert_array_equal(before, after)
    return dict(
        loss=float(value),
        finite_gradients=True,
        checkpoint_roundtrip=True,
        next_update_equal=True,
        inference_shape=list(a.shape),
    )


def fastwam(method_filter=None):
    from fastwam_tpu import load_config
    from fastwam_tpu.models.fastwam import FastWAM
    from fastwam_tpu.models.factory import adapt

    with tempfile.TemporaryDirectory(prefix="directact-config-") as temp:
        native = Path(temp) / "native.yaml"
        text = (ROOT / "configs/native/robotwin.template.yaml").read_text()
        cpu_fields = {"TPU_ZONE": "example1-a", "TPU_ACCELERATOR": "cpu", "TPU_RUNTIME_VERSION": "local"}
        native.write_text(re.sub(
            r"\$\{([A-Z_]+)\}", lambda m: cpu_fields.get(m[1], "gs://bucket/" + m[1].lower()), text
        ))
        cfg, batch = small_model_config(native), make_micro(11)
    for method in ("flow_matching", "directact", "endpoint_fm", "meanflow"):
        if method_filter and method != method_filter:
            continue
        recipe = get("fastwam_robotwin_" + method)
        model = adapt(FastWAM(cfg, rngs=nnx.Rngs(42), scan_layers=True, remat_policy="full"), recipe)
        inp = model.build_inputs(batch)

        def loss(m):
            return m.training_loss(batch, jax.random.key(7))[0]

        def infer(m):
            return m.infer_action(
                first_frame_latents=inp.latents[:, :, :1],
                noise_action=jax.random.normal(jax.random.key(42), batch["action"].shape),
                context=inp.context,
                context_mask=inp.context_mask,
                proprio=None,
                num_inference_steps=10 if method == "flow_matching" else 1,
            )

        print(json.dumps(dict(method=method, **check_model(model, loss, infer))), flush=True)
        jax.clear_caches()


def pi_vla(method_filter=None):
    from flax import linen as nn
    from openpi.models import gemma, pi0
    from directact_pi.factory import config

    class TinyVision(nn.Module):
        num_classes: int
        variant: str
        pool_type: str
        scan: bool
        dtype_mm: object

        @nn.compact
        def __call__(self, x, train=False):
            return nn.Dense(self.num_classes, dtype=self.dtype_mm)(x.mean((1, 2))[:, None, :]), {}

    pi0._siglip.Module = TinyVision
    gemma.PALIGEMMA_VOCAB_SIZE = 128
    original = gemma.get_config
    gemma.get_config = lambda v: (
        gemma.Config(width=32, depth=1, mlp_dim=64, num_heads=2, num_kv_heads=1, head_dim=16)
        if v == "dummy"
        else original(v)
    )
    for method in ("flow_matching", "directact", "endpoint_fm", "meanflow"):
        if method_filter and method != method_filter:
            continue
        cfg = dataclasses.replace(
            config(get("pi_vla_libero_" + method)),
            paligemma_variant="dummy",
            action_expert_variant="dummy",
            max_token_len=2,
        )
        model = cfg.create(jax.random.key(42))
        obs = cfg.fake_obs(batch_size=1)
        actions = jax.random.normal(jax.random.key(6), (1, 10, 7))

        def loss(m):
            return m.compute_loss(jax.random.key(7), obs, actions, train=False).mean()

        def infer(m):
            return m.sample_actions(jax.random.key(0), obs, num_steps=10 if method == "flow_matching" else 1)

        print(json.dumps(dict(method=method, **check_model(model, loss, infer))), flush=True)
        jax.clear_caches()


LAYERS = 2

HEADS = 2

HEAD_DIM = 8

VIDEO_DIM = 16

ACTION_HIDDEN = 8

TEXT_DIM = 12

FREQ_DIM = 16

IN_CH = 4

ACTION_DIM = 3

PROPRIO_DIM = 3

ACTION_TOKENS = 8

CONTEXT_LEN = 5
LATENT_T, LATENT_H, LATENT_W = 3, 4, 4


def small_model_config(native):
    from fastwam_tpu import load_config

    config = load_config(native, configs_dir=native.parent)
    video = dataclasses.replace(
        config.model.video_dit_config,
        hidden_dim=VIDEO_DIM,
        ffn_dim=2 * VIDEO_DIM,
        num_heads=HEADS,
        attn_head_dim=HEAD_DIM,
        num_layers=LAYERS,
        freq_dim=FREQ_DIM,
        text_dim=TEXT_DIM,
        in_dim=IN_CH,
        out_dim=IN_CH,
        action_dim=ACTION_DIM,
    )
    action = dataclasses.replace(
        config.model.action_dit_config,
        action_dim=ACTION_DIM,
        hidden_dim=ACTION_HIDDEN,
        ffn_dim=2 * ACTION_HIDDEN,
        num_heads=HEADS,
        attn_head_dim=HEAD_DIM,
        num_layers=LAYERS,
        freq_dim=FREQ_DIM,
        text_dim=TEXT_DIM,
    )
    return dataclasses.replace(
        config.model, video_dit_config=video, action_dit_config=action, proprio_dim=PROPRIO_DIM
    )


def make_micro(seed: int, batch: int = 2) -> dict:
    """A microbatch with exactly the keys `training_loss` accepts."""
    rng = np.random.default_rng(seed)

    def draw(*shape):
        return jnp.asarray(rng.standard_normal(shape), jnp.float32)

    image_frames = 4 * (LATENT_T - 1) + 1
    return {
        "latents": draw(batch, IN_CH, LATENT_T, LATENT_H, LATENT_W),
        "action": draw(batch, ACTION_TOKENS, ACTION_DIM),
        "proprio": draw(batch, ACTION_TOKENS, PROPRIO_DIM),
        "context": draw(batch, CONTEXT_LEN, TEXT_DIM),
        "context_mask": jnp.ones((batch, CONTEXT_LEN), bool),
        "image_is_pad": jnp.zeros((batch, image_frames), bool),
        "action_is_pad": jnp.zeros((batch, ACTION_TOKENS), bool),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("backend", choices=["fastwam", "pi_vla"])
    parser.add_argument("--method", choices=["flow_matching", "directact", "endpoint_fm", "meanflow"])
    args = parser.parse_args()
    if any(d.platform != "cpu" for d in jax.devices()):
        parser.error("Run with JAX_PLATFORMS=cpu; this diagnostic does not need an accelerator")
    globals()[args.backend](args.method)
