# Quick start

[Documentation](README.md) · [Model index](CHECKPOINTS.md) · [Troubleshooting](TROUBLESHOOTING.md)

## Explore without a GPU

The metadata tools require only Python 3.10 or newer. No model installation, accelerator or weight download is needed for these commands:

```bash
git clone https://github.com/iPPLab/DirectAct.git
cd DirectAct
python3 scripts/catalog.py --benchmark robotwin --method DirectAct
python3 scripts/checkpoints.py inspect fastwam_robotwin_directact
python3 scripts/train.py fastwam_robotwin_directact
```

The first command lists matching recipes. The next two print the selected checkpoint metadata and training settings; **they do not start training**. To check the repository contracts, run `python3 -m unittest discover -s tests -v`.

## Find the right recipe

```bash
# Checkpoints: filter by benchmark and method.
python3 scripts/catalog.py --benchmark franka
python3 scripts/catalog.py --benchmark libero --method MeanFlow

# Evaluation IDs: inspect the selected H/K and expert-call count.
python3 scripts/catalog.py --benchmark robotwin --method FlowMatching --evaluations
python3 scripts/evaluate.py robotwin_flow_matching
```

Methods are FlowMatching, Endpoint FM, MeanFlow and DirectAct. Add `--json` for machine-readable records. Checkpoint IDs select weights; evaluation IDs additionally select execution schedules, integration counts and scene cohorts. Changing K alone does not create a new checkpoint.

## Prepare for execution

| Step | Where to look |
| --- | --- |
| Choose a model and native interface | [Model cards](CHECKPOINTS.md) |
| Prepare a backend and external assets | Sections below |
| Configure training | [Training and recovery](TRAINING.md) |
| Supply processed inputs | [Inference boundary](INFERENCE.md) |
| Match scenes and instructions | [Reproducibility](REPRODUCIBILITY.md) |

### Backend environment

Install either backend using its pinned uv project; see [environment setup](../envs/README.md). Clean CPU installations are checked separately. Keep backend and simulator environments separate. Inspection and registry tests use only Python's standard library.

### External assets

[Download and verify a checkpoint](CHECKPOINTS.md#selected-publication) from the [14 published inference exports](https://huggingface.co/yuanhao-guo/DirectAct). The [pinned manifest](../configs/public_checkpoints.json) maps the ten default recipes to the corresponding weights. The five-task multi-route policies are separate.

Full-policy inference also requires the matching normalization statistics and backend assets, including the Wan VAE for Fast-WAM or the PaliGemma tokenizer for the VLA. See [asset requirements](../configs/assets.json) and follow upstream access terms. If you already have local parameters, bind the corresponding folder and check the inventory.

```bash
python3 scripts/checkpoints.py bind pi_vla_libero_directact --path /path/to/orbax
python3 scripts/checkpoints.py verify pi_vla_libero_directact
```

`verify` checks file inventory. Add `--full` to hash all files; this does not prove tensor parity. Inference exports do not contain optimizer, sampler, or RNG state needed for resumable training.

### Evaluated interfaces

Use native actions: RoboTwin 14, LIBERO 7, Franka 8. Convert outputs to FP32 before denormalization. Match camera order, image processing, normalization, gripper convention, and K to the model card. `scripts/infer.py` produces normalized actions, not robot commands.

Built-in simulator adapters and frozen scene manifests are included; see [evaluation](EVALUATION.md). Standard and supplemental LIBERO cohorts remain separate. Consult [RELEASE_STATUS.md](RELEASE_STATUS.md) for the hardware acceptance checks still needed before claiming reproduction. Training seeds are documented in [REPRODUCIBILITY.md](REPRODUCIBILITY.md).
