# Troubleshooting

[Documentation](README.md) · [Quick start](GETTING_STARTED.md)

| Symptom | What to check |
| --- | --- |
| A command prints JSON and exits | `train.py` and `evaluate.py` preview settings by default. Execution requires explicit runtime assets and `--execute`; see [training](TRAINING.md) and [evaluation protocols](CONFIGURATION.md). |
| “Unknown experiment ID” | Checkpoint IDs and evaluation IDs differ. Use `python3 scripts/catalog.py --evaluations` for evaluation IDs. |
| “Bind checkpoint weights first” | Weights are not bundled. Check [availability](CHECKPOINTS.md#selected-publication), then bind an existing local export with `scripts/checkpoints.py bind ID --path /path/to/export`. |
| “Checkpoint byte inventory differs” | Confirm the export matches the selected model card and is complete. An inference export and a full training recovery checkpoint are different artifacts. |
| Missing JAX or backend imports | Use the matching backend environment from `envs/`; metadata inspection requires only Python, while execution needs model dependencies. Keep the simulator environment separate. |
| Inference rejects input dimensions | Match the model card: RoboTwin uses 14 actions, LIBERO 7, and Franka 8. Check batched state, camera ordering and normalization in the [inference guide](INFERENCE.md). |
| Changing K appears to require new weights | K controls execution of a predicted chunk; reuse weights when only K changes. H changes the prediction horizon and selects a different recipe. |
| One-step FlowMatching does not match Endpoint FM | These are different experiments: fewer integration steps reuse FlowMatching weights; Endpoint FM is trained separately. See the [method comparison](METHOD.md#the-comparison-has-two-levels). |

For a reproducible report, include the recipe or evaluation ID, exact command, traceback, environment versions, hardware, and input shapes. Include H/K/call count for control discrepancies. Do not attach private demonstrations or credentials.
