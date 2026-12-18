"""Portable full-state loop around the shared native7 dataset and update kernels.

A new training launcher needs device acceptance before it is claimed to reproduce
paper scores. No training is launched automatically when importing this module.
"""


def run(recipe, runtime):
    import json, time, hashlib, inspect
    import jax, jax.numpy as jnp, numpy as np
    import gcsfs
    from flax import nnx
    from openpi.models import tokenizer
    from openpi.training import optimizer, sharding
    from directact_pi import checkpoint as ckpt
    from directact_pi.factory import config
    from directact_pi import training_kernel as kernel, data as data_module

    if runtime.get("multihost", True):
        jax.distributed.initialize()
    cfg = config(recipe)
    host = jax.process_index()
    hosts = jax.process_count()
    devices = jax.device_count()
    batch = int(recipe["training_batch"])
    micro = int(runtime.get("micro_batch", batch))
    fsdp = int(runtime.get("fsdp_devices", min(8, devices)))
    if micro % devices or batch % micro:
        raise ValueError("Micro batch must divide the effective batch and be divisible by device count")
    mesh = sharding.make_mesh(fsdp)
    repl = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    ds = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    opt = recipe["optimizer"]
    args = dict(micro_batch=micro, effective_batch=batch, ema_decay=opt["ema_decay"])
    lr = optimizer.CosineDecaySchedule(
        **{k: opt[k] for k in ["warmup_steps", "peak_lr", "decay_steps", "decay_lr"]}
    ).create()
    tx = optimizer.AdamW(
        **{k: opt[k] for k in ["b1", "b2", "eps", "weight_decay", "clip_gradient_norm"]}
    ).create(lr)
    tok = tokenizer.PaligemmaTokenizer(200, model_path=runtime["tokenizer"])

    def dataset(step):
        kw = dict(
            prefixes=runtime["data_prefixes"],
            stats_path=runtime["stats"],
            tokenizer=tok,
            cache=runtime["cache"],
            host_id=host,
            n_hosts=hosts,
            batch_size=batch,
            seed=recipe["seed"],
            start_step=step,
        )
        sig = inspect.signature(data_module.Dataset)
        if "horizon" in sig.parameters:
            kw["horizon"] = recipe["prediction_horizon"]
        if "cache_format" in sig.parameters:
            kw["cache_format"] = runtime.get("cache_format", "npy")
        return data_module.Dataset(**kw).start()

    run = runtime["run_root"].rstrip("/")
    if not run.startswith("gs://"):
        raise ValueError("Native resilient checkpoint writer requires a gs:// run root")
    # Preserve same-region IO contract and avoid hidden inter-region streams.
    from urllib.parse import urlparse
    from google.cloud import storage

    client = storage.Client()
    regions = {
        client.get_bucket(urlparse(p).netloc).location.upper()
        for p in [run, runtime["initialization"], *runtime["data_prefixes"]]
        if p.startswith("gs://")
    }
    if len(regions) != 1:
        raise ValueError("Training data, initialization and checkpoints must be in one region")
    source = dataset(0)
    audit = source.state()
    source.close()
    contract = dict(
        recipe=recipe,
        sampler=audit,
        micro_batch=micro,
        hosts=hosts,
        devices=devices,
        region=next(iter(regions)),
        precision="native FP32 parameters/Adam/EMA and BF16 model computation",
    )
    raw = json.dumps(contract, sort_keys=True).encode()
    digest = hashlib.sha256(raw).hexdigest()
    token = np.frombuffer(bytes.fromhex(digest), np.uint8).copy()
    fs = gcsfs.GCSFileSystem()
    rp = run.removeprefix("gs://")
    writer = ckpt.Checkpointer(run, keep_last=recipe["keep_full_last"], keep_bf16_last=1)
    if host == 0:
        if fs.exists(rp + "/release_contract.json") and fs.cat_file(rp + "/release_contract.json") != raw:
            raise ValueError("Resume contract differs")
        fs.pipe_file(rp + "/release_contract.json", raw)
    shape = nnx.state(nnx.eval_shape(cfg.create, jax.random.key(recipe["seed"]))).to_pure_dict()
    train_rng = jax.random.split(jax.random.PRNGKey(recipe["seed"]))[0]
    abstract_state = jax.eval_shape(
        lambda x: kernel.State(jnp.array(0, jnp.int32), x, tx.init(x), x, train_rng), shape
    )
    placement = sharding.fsdp_sharding(abstract_state, mesh)
    abstract = jax.tree.map(
        lambda x, s: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=s), abstract_state, placement
    )

    def bundle(st, step):
        return {
            "params": st.params,
            "opt_state": {
                "adam": st.opt,
                "ema": st.ema,
                "rng": st.rng,
                "contract_sha256": token,
                "sampler_next_step": np.asarray(step, np.int64),
            },
            "step": np.asarray(step, np.int64),
        }

    holder = {}

    def apply(restored):
        v = restored["opt_state"]
        step = int(restored["step"])
        if np.asarray(v["contract_sha256"]).tobytes().hex() != digest or int(v["sampler_next_step"]) != step:
            raise ValueError("Checkpoint/sampler contract mismatch")
        holder["state"] = kernel.State(
            jax.device_put(np.asarray(step, np.int32), repl),
            restored["params"],
            v["adam"],
            v["ema"],
            v["rng"],
        )

    start = (
        ckpt.resume(writer.full_root, lambda: bundle(abstract, 0), apply_restored=apply, allow_fresh=True) - 1
    )
    if holder:
        state = holder.pop("state")
    else:
        params = kernel.restore_base(runtime["initialization"], cfg, mesh)
        # MeanFlow adds zero-output interval parameters to the common initializer.
        state = kernel.State(
            jax.device_put(np.asarray(0, np.int32), repl),
            params,
            jax.jit(tx.init)(params),
            params,
            jax.device_put(train_rng, repl),
        )
    data = dataset(start)
    records = []
    total = int(recipe["training_updates"])
    last = time.monotonic()
    try:
        with mesh, sharding.set_mesh(mesh):
            fn = jax.jit(kernel.build_step(cfg, args, tx), in_shardings=(placement, ds), donate_argnums=(0,))
            for step in range(start, total):
                local = data.batch(step)
                for key in ["episode_id", "window_start"]:
                    local.pop(key, None)
                b = jax.tree.map(lambda x: jax.make_array_from_process_local_data(ds, x), local)
                state, info = fn(state, b)
                jax.block_until_ready(info)
                values = {k: np.asarray(v).item() for k, v in info.items()}
                if not values["finite"]:
                    raise FloatingPointError(values)
                now = time.monotonic()
                row = dict(step=step + 1, **values, seconds_per_step=now - last)
                last = now
                records.append(row)
                if host == 0:
                    print(json.dumps(row), flush=True)
                if (step + 1) % int(recipe["save_every"]) == 0 or step + 1 == total:
                    v = bundle(state, step + 1)
                    if not writer.save(step + 1, v["params"], v["opt_state"], metrics=records):
                        raise RuntimeError("Checkpoint save failed")
                    records = []
            if not writer.save_params_bf16(total, {"params": state.ema}):
                raise RuntimeError("Final EMA export failed")
    finally:
        data.close()
