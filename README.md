<div align="center">

<h1>DirectAct</h1>
<h3>Action Experts Can Just Predict the Action Chunk without Denoising</h3>
<p>One expert call per action chunk. No noise sampling, integration or teacher distillation.</p>
<p><!-- paper-nav --><a href="https://arxiv.org/abs/2612.29037">Paper</a> · <!-- /paper-nav --><a href="https://huggingface.co/ipplab/DirectAct">Checkpoints</a> · <a href="https://huggingface.co/datasets/ipplab/DirectAct-MultiRoute">Dataset</a> · <a href="multiroute/README.md">Multi-route study</a> · <a href="#results">Results</a> · <a href="docs/METHOD.md">Method</a> · <a href="docs/DEMO.md">Robot demos</a> · <a href="#get-started">Get started</a> · <a href="docs/README.md">Docs</a> · <a href="README_zh.md">中文</a></p>
<a href="https://github.com/iPPLab/DirectAct/actions/workflows/registry-checks.yml"><img src="https://github.com/iPPLab/DirectAct/actions/workflows/registry-checks.yml/badge.svg" alt="Registry and protocol checks"></a>

</div>

**Can a robot skip denoising and still complete the task?** On 50 RoboTwin tasks, DirectAct reaches **91.03%** success in one expert call. Ten-step FlowMatching reaches **91.26%**. Across RoboTwin, LIBERO and real-world Franka trials, the action expert runs **7.74–9.47×** faster and the full policy runs **1.19–1.98×** faster.

[![Animated paper Figure 1: observations and instruction populate a layerwise KV cache; each action-expert call recomputes its Q/K/V and reads cached condition K/V through MoT attention; FlowMatching updates noise over ten calls, while DirectAct predicts actions from zero content in one call.](docs/media/method-web.webp)](docs/METHOD.md)

DirectAct sets the **projected action content** to zero. The same action expert uses positions, images, instructions and robot state to predict the demonstrated actions. Both the conditioning backbone and the expert keep their original architectures. [Paper Figure 1](docs/media/overview.pdf) · [Static preview](docs/media/method-web.svg) · [How it works](docs/METHOD.md)

## Results

We match training data and budgets within each setting. Fast-WAM retains its video prediction objective on RoboTwin and Franka. LIBERO uses a π-style VLA based on π₀.₅. **Bold** marks the highest success rate (%) and <ins>underlining</ins> marks the second highest.

| Method | Expert calls | RoboTwin | LIBERO | Real-world Franka |
| --- | ---: | ---: | ---: | ---: |
| FlowMatching | 10 | **91.26** | 93.48 | **89.50** |
| Endpoint FM | 1 | 88.89 | 90.18 | / |
| MeanFlow | 1 | 79.14 | **94.65** | / |
| **DirectAct (ours)** | **1** | <ins>91.03</ins> | <ins>94.15</ins> | <ins>88.50</ins> |

RoboTwin: average across both conditions, 6,600 episodes/method. LIBERO: four-suite average, 3,000 episodes/method. Franka: four tasks, 200 trials/method. `/` = not evaluated. [Evaluation protocols →](docs/RESULTS.md)

## Inference speed

![Two distinct latency measurements: full policy on the left and action expert alone on the right. RoboTwin policy: 144.30 to 72.79 ms, 49.6% less time; expert: 73.66 to 7.97 ms, 89.2% less time.](docs/media/speed-comparison.svg)

## Training cost

**DirectAct costs about as much per update as FlowMatching and needs no teacher distillation.** On RoboTwin Clean, DirectAct reaches **88.24%** after 15,000 updates, about **4.7 percentage points** ahead of ten-step FlowMatching. Both exceed 91% by 22,600 updates. [Learning curves](docs/RESULTS.md#learning-on-robotwin)

![Training comparison: FlowMatching, Endpoint FM, MeanFlow and DirectAct. DirectAct and MeanFlow both use one expert call at inference. DirectAct takes 11.4% less time per training update on Fast-WAM/RoboTwin and 39.0% less on π-style VLA/LIBERO, while remaining close to FlowMatching.](docs/media/training-cost.svg)

## When does route ambiguity matter?

DirectAct leads ten-step FlowMatching in Recipes 1 and 2 and trails it by at most 1.11 percentage points in Recipes 3 and 5. In all four, each scene has **one demonstrated route**. What changes when the **same observation** admits two routes?

[![Five RoboTwin tasks. Each scene shows route A, the mean action and route B side by side.](multiroute/media/routes.webp)](multiroute/README.md)

*One simulated scene per task. The center panel executes the average of the two expert commands at each step. It illustrates a possible failure, without assuming that DirectAct predicts this midpoint.*

| Demonstrations | FlowMatching | DirectAct | MeanFlow | Endpoint FM |
|:--|--:|--:|--:|--:|
| 1 · A only | <ins>93.69</ins> ± 2.58 | **96.92** ± 1.07 | 81.67 ± 4.99 | 89.95 ± 1.03 |
| 2 · 75/25 across scenes | <ins>91.11</ins> ± 1.58 | **94.19** ± 0.44 | 74.95 ± 4.38 | 77.83 ± 5.31 |
| 3 · 50/50 across scenes | **89.24** ± 1.54 | <ins>88.13</ins> ± 0.32 | 77.63 ± 4.72 | 72.58 ± 8.03 |
| 4 · Different routes per scene | **90.56** ± 0.49 | 75.25 ± 1.83 | <ins>75.61</ins> ± 1.45 | 57.12 ± 6.50 |
| 5 · Same route twice per scene | **84.90** ± 1.32 | <ins>84.14</ins> ± 1.89 | 62.42 ± 5.31 | 64.09 ± 0.52 |

Each policy starts at the branch point in 660 scenes across five tasks. Scores are mean success (%) ± sample standard deviation over three training seeds. Each row marks the **highest** and <ins>second-highest</ins> mean.

**Compare Recipes 5 and 4.** Each uses the same 100 scenes per task and domain, two demonstrations per scene and an overall 50/50 route split. Switching from two demonstrations of one route to one of each lowers DirectAct from **84.14% to 75.25%**, mostly on block stacking. FlowMatching rises from 84.90% to 90.56%.

**How much do the first actions matter?** On a matched subset of 200 Recipe 4 evaluation scenes, DirectAct succeeds **74.00%** of the time on its own. Giving it the first 24 expert actions raises success to **91.42%** averaged over routes A and B. Executing their midpoint instead yields **67.83%**.

[All five tasks and replays](multiroute/RESULTS.md) · [Recipes and interventions](multiroute/README.md)

## On the robot

[![Four Franka tasks with FlowMatching and DirectAct side by side. Open the full 1080p video.](docs/media/real-world-preview.webp)](docs/media/real-world-demo.mp4)

<p align="center"><b>Flip · Insert · Load · Stack</b><br>
20 s preview · 1× speed · <a href="docs/media/real-world-demo.mp4">Watch the full video (1080p, 2:43)</a></p>

![Four Franka tasks: DirectAct leads on bracket flipping and basket loading; FlowMatching leads on insertion and stacking. Each method has 50 trials per task.](docs/media/franka-task-results.png)

In these trials, DirectAct performed better on grasping-related tasks; FlowMatching performed better on tasks requiring precise alignment. The video shows selected executions; task scores summarize all trials.

## Get started

**Explore without a GPU.** These commands read metadata; they do not download weights or launch training.

```bash
git clone https://github.com/iPPLab/DirectAct.git
cd DirectAct
python3 multiroute/reproduce.py
python3 multiroute/reproduce.py --guidance
python3 scripts/catalog.py --benchmark robotwin --method DirectAct
python3 scripts/checkpoints.py inspect fastwam_robotwin_directact
python3 scripts/train.py fastwam_robotwin_directact  # preview the recipe
```

**[Quick start](docs/GETTING_STARTED.md) · [Model index](docs/CHECKPOINTS.md) · [Training](docs/TRAINING.md) · [Inference](docs/INFERENCE.md)**

Download, verify and bind the RoboTwin DirectAct weights (about 8.8 GiB). For camera inputs, see [required assets](docs/GETTING_STARTED.md#external-assets).

```bash
python3 -m pip install huggingface_hub
python3 scripts/download_checkpoint.py fastwam_robotwin_directact --output ./models
python3 scripts/checkpoints.py bind fastwam_robotwin_directact --path ./models/robotwin/directact/huber/params
```

<details>
<summary>RoboTwin / Franka recipes</summary>

| Model | FlowMatching | DirectAct | Predict / execute | Action dimensions |
| --- | --- | --- | --- | ---: |
| Fast-WAM / RoboTwin | [Recipe](configs/robotwin/flow_matching.json) | [Recipe](configs/robotwin/directact.json) | 32 / 24 | 14 |
| Fast-WAM / Franka | [Recipe](configs/franka/flow_matching.json) | [Recipe](configs/franka/directact.json) | 32 / 16 | 8 |

</details>

Main configurations cover four methods on RoboTwin and LIBERO, plus FlowMatching and DirectAct on Franka. [14 published checkpoints](https://huggingface.co/ipplab/DirectAct). [Model index](docs/CHECKPOINTS.md) · [Release status](docs/RELEASE_STATUS.md) · [Reproducibility](docs/REPRODUCIBILITY.md) · [Troubleshooting](docs/TROUBLESHOOTING.md)

<!-- publication-links:start -->
[Project](https://github.com/iPPLab/DirectAct) · [Paper](https://arxiv.org/abs/2612.29037) · [Citation](CITATION.md)
<!-- publication-links:end -->

## Credits and license

Built on [FastWAM-JAX](https://github.com/iPPLab/FastWAM-JAX), Fast-WAM, Wan, OpenPI, PaliGemma, RoboTwin, LIBERO, and MeanFlow.

[Third-party notices](THIRD_PARTY_NOTICES.md) · [Contributing](CONTRIBUTING.md) · [MIT license](LICENSE)

Third-party code and model assets retain their original terms.

## Acknowledgments

This research was supported in part with Cloud TPUs from Google's [TPU Research Cloud (TRC)](https://sites.research.google/trc/about/).
