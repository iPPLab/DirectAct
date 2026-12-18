# DirectAct 文档导航

[项目首页](../README_zh.md) · [English](README.md)

| 想做什么 | 从这里开始 | 下一步 |
| --- | --- | --- |
| 查看多路线实验 | [五种数据配方](../multiroute/README.md) | [逐任务结果和回放](../multiroute/RESULTS.md) |
| 了解方法与结果 | [方法原理](METHOD.md) | [结果和分析](RESULTS.md) |
| 浏览代码与配置 | [无需 GPU 的快速开始](GETTING_STARTED.md#explore-without-a-gpu) | [查找实验配置](GETTING_STARTED.md#find-the-right-recipe) |
| 运行已训练模型 | [权重发布状态](CHECKPOINTS.md#selected-publication) | [输入输出约定](INFERENCE.md) |
| 训练模型 | [环境与资产准备](GETTING_STARTED.md#prepare-for-execution) | [训练预算与恢复](TRAINING.md) |
| 复现实验 | [实验设置](CONFIGURATION.md) | [种子和场景协议](REPRODUCIBILITY.md) |
| 了解真机部署 | [Franka 模型卡](model_cards/fastwam_franka_directact.md) | [真机演示](DEMO.md) |

```bash
python3 scripts/catalog.py --benchmark robotwin --method DirectAct
python3 scripts/catalog.py --benchmark libero --method FlowMatching --evaluations
```

这些命令只读取配置，不会启动训练或测评。代码与配置已提供；[下载模型权重](https://huggingface.co/yuanhao-guo/DirectAct) · [复算五任务实验](../multiroute/README.md)。重组后的完整运行验证进度见[发布状态](RELEASE_STATUS.md)。

[常见问题](TROUBLESHOOTING.md) · [反馈问题](https://github.com/iPPLab/DirectAct/issues/new/choose)
