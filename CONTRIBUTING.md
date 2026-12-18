# Contributing

Start with [troubleshooting](docs/TROUBLESHOOTING.md), or use the [bug report form](https://github.com/iPPLab/DirectAct/issues/new/choose).

Include the checkpoint or experiment ID when reporting behavior. Useful reports specify environment, compute/export dtype, H/K/N, input shapes, and the exact error. Do not post credentials, private demonstrations, or robot-controller endpoints.

```bash
python3 -m unittest discover -s tests -v
```

For numerical changes, compare fixed batches and seeded inference against the existing implementation. Preserve native dimensions, normalization, and master/compute/export dtypes. Test full-state save/restore when changing training. Update experiment contracts for scientific-setting changes; do not silently replace scene states or historical weights.

Registry tests do not establish full training or simulator parity. Report only checks actually run. Retain upstream attribution and license notices.

## Public terminology

Use **FlowMatching**, **Endpoint FM**, **MeanFlow**, and **DirectAct** in prose, tables, legends, image labels, and model display names. Describe integration counts separately: “FlowMatching (10 integration steps)” or “FlowMatching (1 integration step)”. A single integration step with FlowMatching weights is distinct from separately trained Endpoint FM.

Keep method names free of loss suffixes in the homepage. Specify objectives where needed for reproducibility in configuration and model-card details. Preserve existing configuration keys, checkpoint IDs, filenames, and upstream APIs; presentation changes must not change their meaning.

Public code is organized around main methods and benchmark interfaces. Keep ablation grids and manuscript source outside the runtime package. See [project/publication workflow](docs/RELEASING.md).
