# Release status

The source contains ten main configurations: four Fast-WAM/RoboTwin methods, four π-style VLA/LIBERO methods, and FlowMatching/DirectAct on Franka. Manuscript source, ablation grids, internal scheduler scripts and local weights are outside the release.

## Completed source preparation

- [14 model exports](CHECKPOINTS.md) at a pinned Hugging Face revision. Main recipe IDs resolve to ten defaults.
- [Multi-route metadata](../multiroute/README.md) includes the training and validation indices, logged outcomes and CPU analysis. [Download the demonstrations and evaluation scenes](https://huggingface.co/datasets/ipplab/DirectAct-MultiRoute) from Hugging Face. Simulator assets are distributed separately.

- Separate, relative-path uv environments and rebuilt lockfiles; clean CPU installations of both backends.
- MIT license for project contributions, retained upstream licenses, and pinned public FastWAM-JAX provenance for the earlier ports.
- Built-in simulator adapters, localhost model serving, per-episode crash/timeout isolation, resumable results and explicit incomplete/error counts.
- Complete paired RoboTwin66 manifests: 6,600 scene/instruction entries with archived initial-observation signatures; standard/supplemental LIBERO manifests remain separate.
- Source/credential scans, decoded PDF metadata/text checks, and regression tests for scene pairing, control conventions, transport and safe cache permissions.
- CPU numerical, gradient and checkpoint checks; see [validation records](release_validation.json) and [earlier source parity](verification.json).

### Checked on CPU

- Both changed defaults (RoboTwin DirectAct and LIBERO Endpoint FM) were checked against their published SHA-256 inventories, restored from the corresponding full local exports and run on synthetic input. Outputs were finite with shapes `[1,32,14]` and `[1,10,7]`.
- Reduced models for both methods passed loss, gradient, inference and checkpoint round-trip checks. This is separate from the benchmark scores, which come from the original experiments.
- The recorded outcomes reproduce the five-recipe main table, the per-task Clean and Randomized breakdown and both the 24-step replacement and short guidance results.

## Before claiming an end-to-end reproduction

- Run the packaged adapters with full released weights on the target GPU/simulator stack. Initial-observation hashes intentionally reject a drifted scene; matching seeds alone is insufficient.
- Verify an accelerator training update and multi-host full-state resume of the packaged launcher. Reduced CPU checks do not establish accelerator-kernel or sharding parity.
- Prepare the original initialization/data assets under their own terms. The public [FastWAM-JAX preparation tools](https://github.com/iPPLab/FastWAM-JAX) document the upstream conversion path; this release does not contain private cloud assets.

These changes do not alter the reported experimental values or the trained model mathematics. Source checks are heuristic, not a guarantee that every possible secret format is absent. See [releasing](RELEASING.md) for the export boundary.
