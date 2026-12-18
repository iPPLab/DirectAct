"""Build methods from settings rather than experiment-specific module names."""

from .config import Config


def config(recipe):
    options = dict(
        method=recipe["method"],
        action_dim=recipe["action_dim"],
        action_horizon=recipe["prediction_horizon"],
        loss_kind=recipe["loss"] if recipe["loss"] in ("huber", "mse") else "mse",
    )
    if recipe["method"] == "meanflow":
        mf = recipe["meanflow"]
        if mf["physical_time_scale"] != 1.0 or mf["physical_interval_scale"] != 1.0:
            raise ValueError("Physical time and intervals must remain normalized")
        options.update(
            meanflow_time_encoding_scale=mf["time_encoding_input_scale"],
            meanflow_interval_encoding_scale=mf["interval_encoding_input_scale"],
            meanflow_loss_power=mf["loss_power"],
            meanflow_off_diagonal_probability=mf["off_diagonal_probability"],
        )
    return Config(**options)


def load_model(recipe, checkpoint, dtype=None):
    import jax.numpy as jnp
    from openpi.models import model as mb

    cfg = config(recipe)
    model = cfg.load(
        mb.restore_params(str(checkpoint), dtype=jnp.bfloat16 if dtype is None else dtype),
        remove_extra_params=False,
    )
    model.eval()
    return model, cfg
