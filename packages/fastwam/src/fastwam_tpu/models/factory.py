"""Four methods using the original native architectures and checkpoint trees."""

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from fastwam_tpu.models.fastwam import FastWAM
from fastwam_tpu.models.meanflow import enable
from fastwam_tpu.models.directact import DirectAct
from fastwam_tpu.inference.load import restore_into


def adapt(model, recipe):
    method = recipe["method"]
    if method == "directact":
        output = model.mot.action.proj_out
        model = DirectAct(
            model,
            rngs=nnx.Rngs(recipe.get("seed", 42)),
            full_mask_probability=1.0,
            action_input_mode="zero",
            loss_kind=recipe["loss"],
        )
        if recipe["benchmark"] == "franka":
            model.masked_output = output
        return model
    if method == "endpoint_fm":
        model.action_endpoint_only = True
        model.action_endpoint_loss_kind = recipe["loss"]
    elif method == "meanflow":
        opts = recipe["meanflow"]
        model = enable(
            model,
            time_scale=opts["physical_time_scale"],
            interval_scale=opts["physical_interval_scale"],
            loss_power=opts["loss_power"],
        )
    elif method != "flow_matching":
        raise ValueError(method)
    return model


def builder(recipe):
    from fastwam_tpu.training.train import build_model

    def build(*args, **kwargs):
        graph, state, tree = build_model(*args, **kwargs)
        with jax.default_device(jax.local_devices(backend="cpu")[0]):
            nnx.replace_by_pure_dict(state, tree)
            model = adapt(nnx.merge(graph, state), recipe)
            graph, state = nnx.split(model)
            tree = jax.tree.map(
                lambda x: np.asarray(x, np.dtype(kwargs["param_dtype"])), nnx.to_pure_dict(state)
            )
        return graph, state, tree

    return build


def load_model(recipe, config, checkpoint, dtype=jnp.bfloat16):
    # Native exported trees are scanned. Released split tower checkpoints are a
    # separate asset format; this loader intentionally accepts native exports only.
    model = FastWAM.from_config(config, rngs=nnx.Rngs(0), dtype=dtype, param_dtype=dtype, scan_layers=True)
    model = adapt(model, recipe)
    return restore_into(model, {"": str(checkpoint)}, param_dtype=dtype)
