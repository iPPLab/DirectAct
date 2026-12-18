# Separate backend environments

Run from the repository root with [uv](https://docs.astral.sh/uv/). The two backends use different JAX/Flax APIs; keep them in separate environments. Local editable packages point at this checkout, not at an internal workspace.

| Backend | Python | JAX | Flax | Orbax |
| --- | --- | --- | --- | --- |
| Fast-WAM | 3.12 | 0.11.0 | 0.12.8 | 0.12.1 |
| π-style VLA | 3.11 | 0.5.3 | 0.10.2 | 0.11.13 |

```bash
# CPU installation and numerical smoke checks; no GPU allocation or weights needed.
uv sync --project envs/fastwam --locked
JAX_PLATFORMS=cpu envs/fastwam/.venv/bin/python scripts/smoke_backend.py fastwam

uv sync --project envs/pi_vla --locked
JAX_PLATFORMS=cpu envs/pi_vla/.venv/bin/python scripts/smoke_backend.py pi_vla
```

Choose one accelerator extra on the target host:

```bash
uv sync --project envs/fastwam --locked --extra tpu
# OR, on an NVIDIA host:
uv sync --project envs/fastwam --locked --extra cuda --extra text

uv sync --project envs/pi_vla --locked --extra cuda
```

The VLA environment uses CPU PyTorch for upstream helper imports; model computation uses JAX. Fast-WAM's `text` extra supplies its CPU UMT5 encoder. CUDA and TPU extras are mutually exclusive. Select a compatible device runtime/driver on the actual training host; a CPU check does not certify accelerator kernels or multi-host restore.

Keep RoboTwin/LIBERO simulator dependencies separate. The [evaluation guide](../docs/EVALUATION.md) connects a simulator process to a model process over localhost. It never installs packages into a running research environment.
