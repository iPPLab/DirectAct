# FlowMatching · franka

[Configuration](../../configs/franka/flow_matching.json) · [Training](../TRAINING.md) · [Inference](../INFERENCE.md)

| Setting | Value |
| --- | --- |
| Model | fastwam |
| Native actions / state | 8 / 8 |
| Prediction horizon / executed prefix | 32 / 16 |
| Expert calls | 10 |
| Training updates / effective batch | 19085 / 256 |
| Training seed | 42 |
| Default loss | mse |
| EMA export | False |
| Export format / precision | Orbax / BF16 |
| Action denormalization | FP32 |

Initializer: `original_wan22_interpolated_action`; not an embodied-pretrained policy. Match observation processing, normalizers and action convention when using this export. Do not pad to another benchmark's action dimension.

Local binding: `checkpoints/franka/flow_matching`. [Download weights](https://huggingface.co/yuanhao-guo/DirectAct/tree/4627dac8d5f437a36416282f2f420e20034f25f3/franka/flow_matching) · [Verify locally](../CHECKPOINTS.md#selected-publication). An inference export does not include the optimizer and sampler state required to resume training.
