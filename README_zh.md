<div align="center">

<h1>DirectAct</h1>
<h3>Action Experts Can Just Predict the Action Chunk without Denoising</h3>
<p>一次调用动作专家，直接生成完整动作块。无需采样噪声、迭代积分或教师蒸馏。</p>
<p><!-- paper-nav --><a href="https://arxiv.org/abs/2612.29037">论文</a> · <!-- /paper-nav --><a href="https://huggingface.co/ipplab/DirectAct">模型权重</a> · <a href="https://huggingface.co/datasets/ipplab/DirectAct-MultiRoute">数据集</a> · <a href="multiroute/README.md">多路线实验</a> · <a href="#结果">结果</a> · <a href="docs/METHOD.md">方法</a> · <a href="docs/DEMO.md">真机演示</a> · <a href="#快速开始">快速开始</a> · <a href="docs/README_zh.md">文档</a> · <a href="README.md">English</a></p>
<a href="https://github.com/iPPLab/DirectAct/actions/workflows/registry-checks.yml"><img src="https://github.com/iPPLab/DirectAct/actions/workflows/registry-checks.yml/badge.svg" alt="源码与协议检查"></a>

</div>

**跳过去噪，机器人还能完成任务吗？** 在 RoboTwin 的 50 个任务上，DirectAct 调用一次动作专家，成功率为 **91.03%**，十步 FlowMatching 为 **91.26%**。在 RoboTwin、LIBERO 和 Franka 真机上，动作专家加速 **7.74–9.47 倍**，完整策略加速 **1.19–1.98 倍**。

[![论文Figure 1动态图：观察和指令先生成逐层KV缓存，动作专家每次调用重新计算自身Q/K/V，并通过MoT注意力读取条件KV缓存；FlowMatching反复更新带噪动作，DirectAct从零内容一次生成完整动作块。](docs/media/method-web.webp)](docs/METHOD.md)

DirectAct 将**投影后的动作内容**置零，保留位置、图像、指令与机器人状态，让动作专家直接预测示范动作。条件主干和动作专家的架构都保持不变。[论文图 1](docs/media/overview.pdf) · [静态预览](docs/media/method-web.svg) · [方法与实现](docs/METHOD.md)

## 结果

同一实验内，各方法使用相同的训练数据和预算。RoboTwin 和 Franka 上的 Fast-WAM 保留视频预测目标，LIBERO 使用基于 π₀.₅ 的 π-style VLA。表中为成功率（%），**加粗为第一名**，<ins>下划线为第二名</ins>。

| 方法 | 专家调用次数 | RoboTwin | LIBERO | Franka真机 |
| --- | ---: | ---: | ---: | ---: |
| FlowMatching | 10 | **91.26** | 93.48 | **89.50** |
| Endpoint FM | 1 | 88.89 | 90.18 | / |
| MeanFlow | 1 | 79.14 | **94.65** | / |
| **DirectAct（我们的方法）** | **1** | <ins>91.03</ins> | <ins>94.15</ins> | <ins>88.50</ins> |

RoboTwin取两种条件平均，每种方法6,600回合；LIBERO取四套件等权平均，每种方法3,000回合；Franka含四个任务，每种方法200次试验。`/`表示未测评。[评测设置 →](docs/RESULTS.md)

## 推理加速

![左侧为完整策略时延，右侧为动作专家时延。RoboTwin完整策略从144.30降至72.79毫秒，耗时减少49.6%；动作专家从73.66降至7.97毫秒，耗时减少89.2%。](docs/media/speed-comparison.svg)

## 训练成本

**DirectAct 每步训练开销接近 FlowMatching，无需教师蒸馏。** 在 RoboTwin Clean 上，DirectAct 训练 15,000 步后成功率达到 **88.24%**，领先十步 FlowMatching 约 **4.7 个百分点**。训练到 22,600 步时，两者都超过 91%。[学习曲线](docs/RESULTS.md#learning-on-robotwin)

![FlowMatching、Endpoint FM、MeanFlow与DirectAct的训练速度对比。DirectAct与MeanFlow均为一步推理。DirectAct每次训练更新比MeanFlow少用11.4%（Fast-WAM/RoboTwin）和39.0%（π-style VLA/LIBERO）的时间，同时与FlowMatching的训练开销接近。](docs/media/training-cost.svg)

## 同一观测有两条可行路线时，会发生什么？

在配方 1、2 中，DirectAct 的成功率高于十步 FlowMatching，在配方 3、5 中分别低 1.11 和 0.76 个百分点。这四种配方中，每个场景都只示范**一条路线**。如果**同一观测对应两条可行路线**，结果会怎样？

[![五个任务的真实仿真回放，从左到右依次为专家 A、动作均值、专家 B](multiroute/media/routes.webp)](multiroute/README.md)

*每个任务展示一个场景，左、中、右依次执行 A、逐步平均的动作和 B。中间逐步执行两个专家动作的算术均值，不能据此断定 DirectAct 预测了均值。*

| 训练数据 | FlowMatching | DirectAct | MeanFlow | Endpoint FM |
|:--|--:|--:|--:|--:|
| 1 · 仅路线 A | <ins>93.69</ins> ± 2.58 | **96.92** ± 1.07 | 81.67 ± 4.99 | 89.95 ± 1.03 |
| 2 · 不同场景 75/25 | <ins>91.11</ins> ± 1.58 | **94.19** ± 0.44 | 74.95 ± 4.38 | 77.83 ± 5.31 |
| 3 · 不同场景 50/50 | **89.24** ± 1.54 | <ins>88.13</ins> ± 0.32 | 77.63 ± 4.72 | 72.58 ± 8.03 |
| 4 · 同场景不同路线 | **90.56** ± 0.49 | 75.25 ± 1.83 | <ins>75.61</ins> ± 1.45 | 57.12 ± 6.50 |
| 5 · 同场景相同路线 | **84.90** ± 1.32 | <ins>84.14</ins> ± 1.89 | 62.42 ± 5.31 | 64.09 ± 0.52 |

每个策略从分叉点开始，在五个任务的 660 个场景上评测。表中为三个训练种子的成功率均值 ± 样本标准差（%）。每行**加粗**和<ins>下划线</ins>分别表示均值第一和第二。

**对比配方 5 和 4。** 每个任务、每个域使用相同的 100 个场景，每场景两条示范，A、B 总量各半。将同一路线示范两次改为两条路线各示范一次后，DirectAct 从 **84.14% 降至 75.25%**，降幅主要来自方块堆叠。FlowMatching 从 84.90% 升至 90.56%。

**最初的动作有多重要？** 在配方 4 的 200 个配对评测场景上，DirectAct 自主执行的成功率为 **74.00%**。先执行 24 步专家动作再交回 DirectAct，两条专家路线的平均成功率为 **91.42%**。如果先执行两条专家路线的平均动作，成功率为 **67.83%**。

[五任务逐项结果与回放](multiroute/RESULTS.md) · [数据配方与干预](multiroute/README.md)

## 真机演示

[![FlowMatching 和 DirectAct 在四项 Franka 任务中的对比。点击观看 1080p 完整视频。](docs/media/real-world-preview.webp)](docs/media/real-world-demo.mp4)

<p align="center"><b>支架翻转 · 圆柱插孔 · 果蔬入篮 · 方块堆叠</b><br>
20 秒精选 · 原速播放 · <a href="docs/media/real-world-demo.mp4">观看完整视频（1080p，2 分 43 秒）</a></p>

![Franka四任务结果：DirectAct在支架翻转和果蔬入篮上领先；FlowMatching在圆柱插孔和方块堆叠上领先。每任务每方法50次试验。](docs/media/franka-task-results.png)

在这组试验中，DirectAct在抓取相关任务上表现更好，FlowMatching在要求精细对齐的任务上表现更好。视频展示选定案例，任务成功率统计全部试验。

## 快速开始

**无需 GPU 即可浏览配置。** 以下命令只读取元数据，不下载权重或启动训练。

```bash
git clone https://github.com/iPPLab/DirectAct.git
cd DirectAct
python3 multiroute/reproduce.py
python3 multiroute/reproduce.py --guidance
python3 scripts/catalog.py --benchmark robotwin --method DirectAct
python3 scripts/checkpoints.py inspect fastwam_robotwin_directact
python3 scripts/train.py fastwam_robotwin_directact  # 预览训练配置
```

**[上手指南](docs/GETTING_STARTED.md) · [模型索引](docs/CHECKPOINTS.md) · [训练](docs/TRAINING.md) · [推理](docs/INFERENCE.md)**

下载、校验并绑定 RoboTwin 的 DirectAct 权重（约 8.8 GiB）。从相机图像推理还需准备[外部资源](docs/GETTING_STARTED.md#external-assets)。

```bash
python3 -m pip install huggingface_hub
python3 scripts/download_checkpoint.py fastwam_robotwin_directact --output ./models
python3 scripts/checkpoints.py bind fastwam_robotwin_directact --path ./models/robotwin/directact/huber/params
```

<details>
<summary>展开 RoboTwin / Franka 配置</summary>

| 模型 | FlowMatching | DirectAct | 预测／执行 | 动作维度 |
| --- | --- | --- | --- | ---: |
| Fast-WAM / RoboTwin | [配置](configs/robotwin/flow_matching.json) | [配置](configs/robotwin/directact.json) | 32 / 24 | 14 |
| Fast-WAM / Franka | [配置](configs/franka/flow_matching.json) | [配置](configs/franka/directact.json) | 32 / 16 | 8 |

</details>

主实验配置包含 RoboTwin / LIBERO 各四种方法，以及 Franka 的 FlowMatching / DirectAct。[14 份公开权重](https://huggingface.co/ipplab/DirectAct)。[模型索引](docs/CHECKPOINTS.md) · [发布状态](docs/RELEASE_STATUS.md) · [复现说明](docs/REPRODUCIBILITY.md) · [常见问题](docs/TROUBLESHOOTING.md)

## 论文与致谢

本项目基于Fast-WAM、Wan、OpenPI、PaliGemma、RoboTwin、LIBERO与MeanFlow。[第三方声明](THIRD_PARTY_NOTICES.md) · [贡献指南](CONTRIBUTING.md)。项目新增代码采用 [MIT 许可证](LICENSE)，第三方代码和模型资产保留原有条款。

<!-- publication-links:start -->
[项目代码](https://github.com/iPPLab/DirectAct) · [论文](https://arxiv.org/abs/2612.29037) · [引用信息](CITATION.md)
<!-- publication-links:end -->
