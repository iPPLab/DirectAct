[← Study](README.md) · [Per-task results](RESULTS.md)

# DirectAct Multi-Route data

The repository includes the **indices, example replays and outcomes**. [DirectAct Multi-Route on Hugging Face](https://huggingface.co/datasets/ipplab/DirectAct-MultiRoute) provides 6,000 training demonstrations, 50 validation demonstrations, text embeddings and 660 evaluation scenes. Re-simulation also requires the matching RoboTwin environment and assets. The benchmark checkpoint collection contains no five-task policies.

## Download

With `huggingface_hub` installed, download the public dataset (about 75 GiB) and verify its files. To preview the four CSV indices, add `--include "manifests/*"` to the download command and skip the full verification.

```bash
hf download ipplab/DirectAct-MultiRoute --repo-type dataset --revision e78c7a73a007a5c60b23a1117c9300981f2b3ea3 --local-dir ./directact-data
(cd ./directact-data && sha256sum -c checksums.sha256)
export ROOT="$PWD/directact-data"
```

## Record layout

| Split | Scenes | Demonstrations or outcomes | Use |
|:--|--:|:--|:--|
| [Training pool](manifests/train_pool.csv) | 2,000 | 6,000 demonstrations | Five selections of 2,000, with overlap |
| [Validation](manifests/validation.csv) | 25 | 50 demonstrations | Clean, paired A/B, outside training |
| [Main](results/main.csv) | 660 | 39,600 outcomes | 60 policies on the same scenes |
| [Interventions](results/prefix24.csv) | 200 | 21,600 new outcomes | Subset of main scenes, recipes 3–5 |

Use split, task, domain and scene slot together. Within the training pool, the route and replicate distinguish demonstrations. A scene slot is an index, not a simulator reset seed. Training rows include the generation seed. The five membership columns select demonstrations without copying files. The validation split is separate from both test cohorts.

Each TWP3 trajectory starts at the branch. It stores three RGB camera streams as JPEG (320 × 240), 14 joint and gripper coordinates, and task text. Training uses the recorded configuration at step t as proprioception and targets starting at t+1. The [reader](../packages/fastwam/src/fastwam_tpu/data/twp.py) parses the binary container. The [sampler](data.py) checks file digests, frame counts and instructions. Route and replicate are never model inputs.

## Local layout and commands

The following layout describes the extracted data expected on every worker.

```text
ROOT/
  clean/episodes/<episode_id>.twp
  randomized/episodes/<episode_id>.twp
  contexts/<task>.npy
```

Use [the native template](../configs/native/multiroute.template.yaml) with the [deployment variables](../docs/TRAINING.md#fast-wam) set on each worker. The [RoboTwin statistics](https://huggingface.co/ipplab/DirectAct/blob/4627dac8d5f437a36416282f2f420e20034f25f3/normalization/robotwin.json) are shared across all recipes. The native Fast-WAM configuration supplies the base initialization, frozen RoboTwin statistics, runtime and output path. The study uses the same task context for both routes. Each host batch must be even. Half of its examples start at the branch, half sample a uniform phase within a selected trajectory. Sampling is uniform over tasks, scenes within each task and selected demonstrations within a scene.

```bash
python3 -m multiroute.study --recipe 4 --method directact --seed 42 > study.json
python3 scripts/train.py study.json --native-config configs/native/multiroute.template.yaml
# With the matching assets, native YAML and training environment installed
python3 scripts/train.py study.json --native-config configs/native/multiroute.template.yaml --multiroute-root "$ROOT" --execute
```

Select recipes 1–5, methods `flow_matching`, `directact`, `meanflow`, `endpoint_fm` and seeds 42–44. Use a distinct run directory per combination. AdamW uses peak LR 0.0001, weight decay 0.01, 643 warmup steps and a 12,870-step cosine schedule stopped at 6,006 updates. Keep the schedule length unchanged when setting the stop step. The study loader does not apply the 50-task validation split. Automatic validation on the separate 25 pairs is outside this launcher.

## Replaying a branch

Restore the exact scene, replay its shared prefix and verify the saved observation and physical state before handing over. Both expert continuations must start at that same branch. Pairing by generation seed alone is insufficient. The five videos are illustrative expert replays, separate from the 660 evaluation scenes.

[study.py](study.py) provides the rollout logic for an adapter with `observe()` and `step(qpos)` including a timeout. Pass the first post-branch expert targets as A and B. The original condition runs the policy immediately. For A, B or M, execute the selected native commands for the first interval, then re-observe and call the policy every 24 actions. The main intervention uses 24 steps. Short guidance uses 3, 6 or 12 expert actions. Matched policy-prefix controls are available at 6, 12 and 24 steps. The adapter must supply simulator state restoration and its own episode limit.

For prefix distances, use normalized actions instead. Flatten the first 24 × 14 values. Divide distance to the midpoint and distance to the nearer expert by the distance between the two experts. The implementation rejects zero separation. Evaluating these metrics on new predictions requires the action traces. Success flags alone are insufficient.
