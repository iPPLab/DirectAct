# Configure a method

The project ships one main configuration per method and benchmark. There are no separate Python implementations for different losses, horizons or training checkpoints.

| Setting | Model | Methods | Actions / state | Predict H / execute K |
| --- | --- | --- | --- | --- |
| RoboTwin | Fast-WAM | FlowMatching, DirectAct, Endpoint FM, MeanFlow | 14 / 14 | 32 / 24 |
| LIBERO | π-style VLA | FlowMatching, DirectAct, Endpoint FM, MeanFlow | 7 / 8 | 10 / 5 |
| Franka | Fast-WAM | FlowMatching, DirectAct | 8 / 8 | 32 / 16 |

For the controlled five-task study, use the [multi-route configuration generator](../multiroute/DATASET.md).

Choose a JSON file in [`configs/robotwin`](../configs/robotwin), [`configs/libero`](../configs/libero) or [`configs/franka`](../configs/franka). Model cards and the default weight identities are in the [checkpoint index](CHECKPOINTS.md).

## Change training settings

Copy a main config to your own JSON file, choose a new `id` and output directory, then inspect it:

```bash
python3 scripts/train.py /path/to/my-config.json
```

- `prediction_horizon`: actions generated per observation. Change this before training; ensure the dataset/native configuration produces matching action chunks.
- `training_batch`, `training_updates`: effective batch and optimizer updates. Micro batch times accumulation equals effective batch; hardware count is not an extra multiplier.
- `loss`: `huber` or `mse` for DirectAct/Endpoint FM. Defaults match the selected control-result configuration; changing the loss does not select a different Python module.
- `seed`, `save_every`, `keep_full_last`: initialization/sampling identity and recovery policy. VLA reads them from JSON. Fast-WAM uses seed 42 for the main benchmarks and the generated JSON seed for the multi-route study; the launcher checks agreement.
- `validation.enabled`, `validation.every`: optional RoboTwin held-out action diagnostics, independent of the optimizer objective.

Do not change a configuration and continue calling its weights the original release model. Give new runs their own checkpoint paths. Exact data processing, precision, normalization and initialization remain part of the method contract.

## Change execution settings

Changing K alone reuses the trained weights. Preview evaluation overrides:

```bash
python3 scripts/evaluate.py libero_directact --execution-steps 3
python3 scripts/evaluate.py robotwin_flow_matching --inference-steps 1
```

`--execution-steps` must be between 1 and H. Integration steps are configurable for FlowMatching; DirectAct, Endpoint FM and MeanFlow use one call. LIBERO evaluates explicit state manifests rather than silently repeating states to reach an arbitrary episode count.

Running a simulator requires a benchmark adapter; see [inference](INFERENCE.md) and [release status](RELEASE_STATUS.md). The project does not bundle the manuscript's ablation queue or intermediate-weight catalog.
