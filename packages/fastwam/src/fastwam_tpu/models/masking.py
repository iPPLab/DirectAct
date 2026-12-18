import math
import jax
import jax.numpy as jnp


def sample_mask(key, valid, full_probability=0.2):
    """Cosine-distributed mask counts, with an explicit all-mask training component."""
    if not 0 <= full_probability <= 1:
        raise ValueError("full_probability must be in [0, 1]")
    kr, kf, ko = jax.random.split(key, 3)
    batch, length = valid.shape
    ratio = jnp.cos(jax.random.uniform(kr, (batch,)) * math.pi / 2)
    ratio = jnp.where(jax.random.uniform(kf, (batch,)) < full_probability, 1.0, ratio)
    count = jnp.minimum(valid.sum(-1), jnp.maximum(1, jnp.ceil(valid.sum(-1) * ratio)))
    order = jnp.argsort(jnp.where(valid, jax.random.uniform(ko, valid.shape), 2.0), axis=-1)
    rank = jnp.argsort(order, axis=-1)
    return valid & (rank < count[:, None])


def masked_mean(values, mask):
    """Equal weighting per nonempty sample, independent of its sampled mask count."""
    count = mask.sum(-1)
    per_sample = jnp.where(mask, values, 0).sum(-1) / jnp.maximum(count, 1)
    return per_sample.sum() / jnp.maximum((count > 0).sum(), 1)
