"""One normalized chunk from a frozen model checkpoint; no simulator or robot I/O."""

import _bootstrap
import argparse, json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("identity")
p.add_argument("--input", required=True, help="NPZ of normalized model inputs; see docs/INFERENCE.md")
p.add_argument("--output", required=True)
p.add_argument("--checkpoint")
p.add_argument("--native-config", help="Resolved FastWAM YAML")
a = p.parse_args()
from directact_common.registry import get, checkpoint

r = get(a.identity)
cp = checkpoint(r, a.checkpoint)
import jax, jax.numpy as jnp, numpy as np

x = dict(np.load(a.input, allow_pickle=False))
if r["model"] == "fastwam":
    if not a.native_config:
        p.error("--native-config is required for FastWAM")
    from fastwam_tpu import load_config
    from fastwam_tpu.models.factory import load_model

    model = load_model(
        r,
        load_config(Path(a.native_config).resolve(), configs_dir=Path(a.native_config).resolve().parent),
        cp,
    )
    noise = jax.random.normal(
        jax.random.key(42),
        (x["context"].shape[0], r["prediction_horizon"], r["action_dim"]),
        dtype=jnp.float32,
    )
    output = model.infer_action(
        first_frame_latents=jnp.asarray(x["latents"]),
        noise_action=noise.astype(model.mot.action.dtype),
        context=jnp.asarray(x["context"]),
        context_mask=jnp.asarray(x["context_mask"]),
        proprio=jnp.asarray(x["proprio"]),
        num_inference_steps=r["inference_steps"],
    )
else:
    from directact_pi.factory import load_model
    from openpi.models import model as mb

    model, cfg = load_model(r, cp)
    d = {k: v for k, v in x.items() if not k.startswith(("image/", "image_mask/"))}
    d["image"] = {k.split("/", 1)[1]: v for k, v in x.items() if k.startswith("image/")}
    d["image_mask"] = {k.split("/", 1)[1]: v for k, v in x.items() if k.startswith("image_mask/")}
    output = model.sample_actions(
        jax.random.key(0), mb.Observation.from_dict(d), num_steps=r["inference_steps"]
    )
y = np.asarray(jax.block_until_ready(output), np.float32)
assert y.shape[1:] == (r["prediction_horizon"], r["action_dim"]) and np.isfinite(y).all()
np.savez(a.output, actions_normalized=y)
print(json.dumps(dict(shape=y.shape, output=a.output, space="normalized actions; not robot commands")))
