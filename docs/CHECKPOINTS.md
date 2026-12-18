# Models and checkpoints

One default configuration per method and setting. All ten defaults have published weights. Four additional loss variants are available.

| Setting | Method | Config | Model card |
| --- | --- | --- | --- |
| robotwin | FlowMatching | [JSON](../configs/robotwin/flow_matching.json) | [Details](model_cards/fastwam_robotwin_flow_matching.md) |
| robotwin | DirectAct | [JSON](../configs/robotwin/directact.json) | [Details](model_cards/fastwam_robotwin_directact.md) |
| robotwin | Endpoint FM | [JSON](../configs/robotwin/endpoint_fm.json) | [Details](model_cards/fastwam_robotwin_endpoint_fm.md) |
| robotwin | MeanFlow | [JSON](../configs/robotwin/meanflow.json) | [Details](model_cards/fastwam_robotwin_meanflow.md) |
| libero | FlowMatching | [JSON](../configs/libero/flow_matching.json) | [Details](model_cards/pi_vla_libero_flow_matching.md) |
| libero | DirectAct | [JSON](../configs/libero/directact.json) | [Details](model_cards/pi_vla_libero_directact.md) |
| libero | Endpoint FM | [JSON](../configs/libero/endpoint_fm.json) | [Details](model_cards/pi_vla_libero_endpoint_fm.md) |
| libero | MeanFlow | [JSON](../configs/libero/meanflow.json) | [Details](model_cards/pi_vla_libero_meanflow.md) |
| franka | FlowMatching | [JSON](../configs/franka/flow_matching.json) | [Details](model_cards/fastwam_franka_flow_matching.md) |
| franka | DirectAct | [JSON](../configs/franka/directact.json) | [Details](model_cards/fastwam_franka_directact.md) |

## Selected publication

[Hugging Face model collection](https://huggingface.co/yuanhao-guo/DirectAct) · [Pinned manifest](../configs/public_checkpoints.json)

The downloader selects by benchmark, method and loss. It verifies the inventory against a pinned digest and hashes every parameter file before reporting success. The bundled recipes select the main results, including Huber for RoboTwin DirectAct and LIBERO Endpoint FM. To download an alternate published objective, add `--loss mse` or `--loss huber` and use the corresponding configuration.

```bash
python3 -m pip install huggingface_hub
python3 scripts/download_checkpoint.py fastwam_robotwin_directact --output ./models
python3 scripts/checkpoints.py bind fastwam_robotwin_directact --path ./models/robotwin/directact/huber/params
python3 scripts/checkpoints.py verify fastwam_robotwin_directact --full
```

The model collection contains final benchmark parameters. Optimizer state, the 60 multi-route models and the trajectory pool are separate. Full-policy execution also needs the appropriate [external assets](GETTING_STARTED.md). File integrity alone does not establish closed-loop performance.
