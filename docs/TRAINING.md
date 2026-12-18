# Training and recovery

| Setting | Effective batch | Updates | Training seed |
| --- | ---: | ---: | ---: |
| Fast-WAM / RoboTwin | 1024 | 29365 | 42 |
| Fast-WAM / Multi-route | 1024 | 6006 | 42, 43, 44 |
| π-style VLA / LIBERO | 256 | 20000 | 42 |
| Fast-WAM / Franka | 256 | 19085 | 42 |

`python3 scripts/train.py ID` previews settings. Use `--execute` only after binding the required assets. A JSON config path can replace ID; see [configuration](CONFIGURATION.md).

## Fast-WAM

Select a [native template](../configs/native) for RoboTwin, Franka or the multi-route study. The paper used v5e-64 for RoboTwin and Franka and primarily v4-64 for the multi-route study. The templates leave deployment settings open.

Set the following variables on each worker or put literal values in a local YAML copy under `.internal/`. The loader only expands the exact placeholder assigned to each field, after YAML parsing. It does not run shell commands or read a .env file.

| Variables | Value |
| --- | --- |
| `TPU_ZONE`, `TPU_ACCELERATOR`, `TPU_RUNTIME_VERSION` | Zone, accelerator type and runtime identifier of your TPU |
| `VIDEO_DIT_ORBAX`, `VAE_ORBAX`, `ACTION_DIT_INIT` | Full GCS URIs for the three initializers |
| `TRAINING_DATA`, `DATASET_STATS`, `TEXT_EMBEDDINGS` | Full GCS URIs for the dataset, statistics and text features |
| `RUNS`, `JAX_CACHE`, `CODE_PACKAGES` | Full GCS URIs for a unique run prefix, compilation cache and code packages |

Keep all paths in one bucket in the TPU region. The following command validates the configuration offline without contacting GCS, initializing JAX or launching training.

```bash
python3 scripts/train.py fastwam_robotwin_directact --native-config configs/native/robotwin.template.yaml
```

Add `--execute` on the prepared workers to train. The launcher checks the actual bucket location against the supplied zone. Confirm the supplied TPU type and runtime match your allocation. The command does not provision or probe hardware.

For a smaller device mesh, lower `training.micro_batch_size` in the local copy if needed. Keep the effective batch, schedule and update count unchanged. A micro batch of 512 with two accumulation steps yields 1,024 examples per update. Check mesh divisibility and per-host batch requirements before training.

[`models/factory.py`](../packages/fastwam/src/fastwam_tpu/models/factory.py) selects the action objective without global monkey-patching. The video objective, model architecture and native checkpoint tree are retained. Franka uses its native 8-dimensional dataset and matching heads; no padding to 14 actions.

The RoboTwin validation observer is optional. Its default uses 275 fixed held-out windows every 2,000 updates and reports Huber/MSE/MAE without gradients. Historical normalization statistics were fitted before this holdout; the observer metadata records that limitation. No hardcoded analysis checkpoint exports run alongside it.

## π-style VLA

Supply `--runtime /path/to/runtime.json`, following [`configs/runtime/pi_vla.example.json`](../configs/runtime/pi_vla.example.json). It binds same-region assets, the run directory and hardware options. One data loader and update kernel serve all four methods. Batch, optimizer, EMA, seed, horizon, update budget and saving cadence come from the selected method config.

Use the original PaliGemma plus interpolated 7-dimensional expert initializer. MeanFlow adds zero-output interval projections; it does not replace shared initial weights. Physical time remains in [0, 1] and the configured embedding scale applies only to the encoding inputs.

## Recovery and precision

By default, save full state every 200 updates and keep the latest two committed recovery points. The final BF16 inference export is separate. Recovery restores parameters, optimizer, EMA where applicable, RNG and sampling progress. An inference-only export cannot resume training.

FP32 parameters/optimizer state and BF16 model computation follow the evaluated implementations. Convert predicted actions to FP32 before denormalization. Keep data, initializer and checkpoints in the same region.

## Execution status

The release includes simulator adapters. The packaged training launcher still needs a first update and a checkpoint save and resume on an accelerator. Prepare original initialization assets separately. See [release status](RELEASE_STATUS.md) for the checks completed on CPU.

## Multi-route RoboTwin

[Generate a study configuration and select its trajectory pool](../multiroute/DATASET.md). The five-task loader uses branch-anchored training and separate validation pairs. Keep its data and output directory separate from the 50-task benchmark.
