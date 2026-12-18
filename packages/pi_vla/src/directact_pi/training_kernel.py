import jax
import jax.numpy as jnp
import optax
import orbax.checkpoint as ocp
from flax import nnx, struct, traverse_util
from openpi.models import model as mb
from openpi.training import sharding


@struct.dataclass
class State:
    step: object
    params: object
    opt: object
    ema: object
    rng: object


def restore_base(path, cfg, mesh):
    with ocp.PyTreeCheckpointer() as c:
        meta = c.metadata(path)["params"]
        ps = sharding.fsdp_sharding(meta, mesh)
        args = jax.tree.map(
            lambda s: ocp.ArrayRestoreArgs(restore_type=jax.Array, dtype=jnp.float32, sharding=s), ps
        )
        p = c.restore(
            path, args=ocp.args.PyTreeRestore(item={"params": meta}, restore_args={"params": args})
        )["params"]
    flat = traverse_util.flatten_dict(p)
    if all(k[-1] == "value" for k in flat):
        p = traverse_util.unflatten_dict({k[:-1]: v for k, v in flat.items()})
    if cfg.method == "meanflow":
        from .methods.meanflow import interval_parameters

        p.update(interval_parameters(1024))
    return nnx.state(cfg.load(p, remove_extra_params=False)).to_pure_dict()


def build_step(cfg, p, tx):
    micro = p["micro_batch"]
    accum = p["effective_batch"] // micro

    def update(st, batch):
        def loss(params, rng, b):
            m = cfg.load(params, remove_extra_params=False)
            m.train()
            return m.compute_loss(rng, mb.Observation.from_dict(b), b["actions"], train=True).mean()

        def add(i, carry):
            value, grad = carry
            part = jax.tree.map(lambda x: jax.lax.dynamic_slice_in_dim(x, i * micro, micro, axis=0), batch)
            rng = jax.random.fold_in(st.rng, st.step)
            if accum > 1:
                rng = jax.random.fold_in(rng, i)
            v, g = jax.value_and_grad(loss)(st.params, rng, part)
            return value + v / accum, jax.tree.map(lambda a, b: a + b / accum, grad, g)

        value, g = jax.lax.fori_loop(0, accum, add, (jnp.zeros(()), jax.tree.map(jnp.zeros_like, st.params)))
        updates, op = tx.update(g, st.opt, st.params)
        params = optax.apply_updates(st.params, updates)
        ema = jax.tree.map(lambda a, b: p["ema_decay"] * a + (1 - p["ema_decay"]) * b, st.ema, params)
        norm = optax.global_norm(g)
        expert = optax.global_norm(
            [
                v
                for k, v in traverse_util.flatten_dict(g).items()
                if "llm" in k and any(x.endswith("_1") for x in k)
            ]
        )
        return State(st.step + 1, params, op, ema, st.rng), {
            "loss": value,
            "grad_norm": norm,
            "expert_grad_norm": expert,
            "finite": jnp.isfinite(value) & jnp.isfinite(norm) & jnp.isfinite(expert),
        }

    return update
