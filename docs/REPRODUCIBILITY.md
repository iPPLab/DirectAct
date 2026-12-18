# Seeds and reproducibility

The main benchmark recipes use **42 as the main training seed**. These are existing implementation defaults, not new randomization choices introduced by repository cleanup.

| Backend | Training seed and use | Source |
| --- | --- | --- |
| Fast-WAM | `seed=42`; model initialization, host/step/microbatch data seeds, training RNG, and fixed trajectory holdout planning derive from it | [`_fixed_training_raw`](../packages/fastwam/src/fastwam_tpu/config.py), [`train.py`](../packages/fastwam/src/fastwam_tpu/training/train.py), [`validation.py`](../packages/fastwam/src/fastwam_tpu/training/robotwin_validation.py) |
| π-style VLA | Dataset seed 42, model initialization key 42, and initial training RNG key 42; dataset epochs use `SeedSequence([seed, epoch])` | [`training.py`](../packages/pi_vla/src/directact_pi/training.py), the shared [`data.py`](../packages/pi_vla/src/directact_pi/data.py) |

Other initialization/RNG constants have separate roles: placeholder trees for restore and inference noise use key 0; some added method-specific modules have their own initialization keys. These are not additional independent training seeds. Full-state resume must restore saved optimizer/RNG state and sampling progress rather than restart from42.

Fast-WAM's native configuration parser exposes a fixed training seed through implementation constants; adding an arbitrary top-level `seed` to its YAML is not supported. VLA reads `seed` from its configuration, default 42. The Fast-WAM launcher checks that the recipe agrees with its native seed.

The separate five-task multi-route study uses seeds 42, 43 and 44. The launcher checks the generated recipe and passes its seed into the native configuration before model initialization and sampling. Keep the main benchmark and study checkpoints separate.

## Evaluation states are separate

Training seed 42 is not a benchmark scene seed. LIBERO [standard](../evaluation/libero/protocols/standard50.json) and [supplemental](../evaluation/libero/protocols/supplement_spatial_long50.json) state manifests identify separate cohorts. RoboTwin evaluation must match scene, instruction, initial-state references, and episode cohort in the [protocols](../configs/protocols.json); the [paired66 manifests](../evaluation/robotwin/README.md) include actual seeds, frozen instructions and initial-observation signatures.

Reproducing a run also requires matching initialization assets, data ordering, normalization, precision, hardware/sharding, and resume state. See [release status](RELEASE_STATUS.md) for completed checks and remaining work.
