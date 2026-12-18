# FlowMatching · libero

[Configuration](../../configs/libero/flow_matching.json) · [Training](../TRAINING.md) · [Inference](../INFERENCE.md)

| Setting | Value |
| --- | --- |
| Model | pi_vla |
| Native actions / state | 7 / 8 |
| Prediction horizon / executed prefix | 10 / 5 |
| Expert calls | 10 |
| Training updates / effective batch | 20000 / 256 |
| Training seed | 42 |
| Default loss | mse |
| EMA export | True |
| Export format / precision | Orbax / BF16 |
| Action denormalization | FP32 |

Initializer: `original_paligemma_interpolated_gemma_expert`; not an embodied-pretrained policy. Match observation processing, normalizers and action convention when using this export. Do not pad to another benchmark's action dimension.

Local binding: `checkpoints/libero/flow_matching`. [Download weights](https://huggingface.co/yuanhao-guo/DirectAct/tree/4627dac8d5f437a36416282f2f420e20034f25f3/libero/flow_matching) · [Verify locally](../CHECKPOINTS.md#selected-publication). An inference export does not include the optimizer and sampler state required to resume training.
