# DirectAct documentation

[Project overview](../README.md) · [中文](README_zh.md) · [Release status](RELEASE_STATUS.md)

## Choose a starting point

| I want to… | Start here | Then |
| --- | --- | --- |
| Study multiple routes | [Five simulated tasks](../multiroute/README.md) | [Per-task results](../multiroute/RESULTS.md) |
| Understand DirectAct | [Method and implementation](METHOD.md) | [Results and analyses](RESULTS.md) |
| Explore the code | [Quick start](GETTING_STARTED.md#explore-without-a-gpu) | [Find a recipe](GETTING_STARTED.md#find-the-right-recipe) |
| Run a trained policy | [Checkpoint availability](CHECKPOINTS.md#selected-publication) | [Input and output formats](INFERENCE.md) |
| Train a model | [Backend and asset setup](GETTING_STARTED.md#prepare-for-execution) | [Training recipes](TRAINING.md) |
| Reproduce a comparison | [Experiment guide](CONFIGURATION.md) | [Seeds and protocols](REPRODUCIBILITY.md) |
| Try real-world control | [Franka model card](model_cards/fastwam_franka_directact.md) | [Robot demonstrations](DEMO.md) |

## Find a recipe

```bash
python3 scripts/catalog.py --benchmark robotwin --method DirectAct
python3 scripts/catalog.py --benchmark libero --method FlowMatching --evaluations
```

These commands only read metadata. They do not download weights or start training.

## Where the code lives

| Path | Purpose |
| --- | --- |
| [`packages/fastwam`](../packages/fastwam) | Fast-WAM model and training implementation |
| [`packages/pi_vla`](../packages/pi_vla) | π-style VLA model and training implementation |
| [`configs`](../configs) | Model identities, recipes and evaluation contracts |
| [`scripts`](../scripts) | Inspect, bind, train, infer and evaluate entry points |
| [`evaluation`](../evaluation) | Benchmark inputs and scene protocols |
| [`envs`](../envs) | Separate backend environments and lockfiles |

## Current availability

Code, recipes and protocol inspection are available. [Download the weights](https://huggingface.co/yuanhao-guo/DirectAct) or [recompute the five-task study](../multiroute/README.md). Backend installation and full execution checks for the reorganized repository are tracked in [release status](RELEASE_STATUS.md); a recipe preview is not a completed reproduction.

[Troubleshooting](TROUBLESHOOTING.md) · [Report an issue](https://github.com/iPPLab/DirectAct/issues/new/choose) · [Contribute](../CONTRIBUTING.md)

For executable evaluation commands, see [Evaluation](EVALUATION.md).
