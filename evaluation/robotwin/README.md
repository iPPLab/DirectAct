# RoboTwin paired replay

`protocols/clean66.json` and `protocols/randomized66.json` contain the final main-table scene identities: 50 tasks × 66 slots per condition. Each entry records the actual scene seed, frozen instruction, available object/texture/clutter metadata, and SHA256 signatures of the initial RGB canvas and qpos. No local probe paths, model outcomes, account IDs or credentials are included.

The signatures were recovered from archived observations; the old temporary directory names are not runtime dependencies. They are strict checks of scene reproduction, not a promise that another driver or simulator version will render byte-identical pixels. Report a mismatch and reconcile assets/version before scoring; do not disable the check to obtain a nicer number.

The built-in adapter uses the MIT-licensed client from:

- repository: https://github.com/iPPLab/FastWAM-JAX
- revision: `54e1ad264eedae85472edda3ddd159557fc46a00`
- file: `eval/rt_client/script/eval_policy_client.py`

Clone that revision and use its RoboTwin environment setup instructions. `upstream.json` pins the client content hash; a different client is rejected. Its simulator/asset installation is external to this code release. The adapter preserves task setup/reset lifecycle, native qpos actions and the first24-of32 action convention, then supplies our localhost policy and frozen scene checks. It does not edit a shared RoboTwin checkout.

See [the evaluation guide](../../docs/EVALUATION.md) for commands.
