# DirectAct on Franka

[![Franka demonstrations: FlowMatching and DirectAct](media/real-world-preview.webp)](media/real-world-demo.mp4)

**[Watch the full comparison in 1080p (MP4, 2 min 43 s)](media/real-world-demo.mp4)**

Fast-WAM policies generate 32 actions and execute 16 before observing again, using native 8-dimensional joint/gripper actions at 30 Hz. The policy methods are ten-step FlowMatching and DirectAct. The original selected demonstrations are shown at 1× playback; shorter source views can remain frozen at their final frame.

| Start | Scene | Video content |
| --- | --- | --- |
| 00:03 | Bracket flipping | Successful examples of both methods |
| 00:36.5 | Cylinder insertion | Successful examples of both methods |
| 00:52.7 | Basket loading | Successful examples of both methods |
| 01:23.7 | Block stacking | Successful examples of both methods |
| 01:51.0 | Grasping / bracket | Contrasting executions, main and wrist views |
| 02:22.3 | Placement / insertion | Contrasting executions, main and wrist views |

The 20-second preview shows five seconds per task at 1× speed. Each side starts at the same stage of the task, so the clips cannot be used to compare completion times. The full video shows DirectAct missing its first grasp, trying again and turning the bracket upright. The last two sections show separate trials from the main and wrist cameras. The MP4 retains all 4,882 frames of the original 1080p stream. The success rates below cover all trials.

![Success rates on each Franka task](media/franka-task-results.png)

| Task | FlowMatching | DirectAct |
| --- | ---: | ---: |
| Bracket flipping | <ins>74% (37/50)</ins> | **86% (43/50)** |
| Basket loading | <ins>84% (42/50)</ins> | **90% (45/50)** |
| Cylinder insertion | **100% (50/50)** | <ins>82% (41/50)</ins> |
| Block stacking | **100% (50/50)** | <ins>96% (48/50)</ins> |

In these trials, DirectAct's gains on bracket flipping and basket loading included successful grasps where FlowMatching did not lift the object. FlowMatching's advantages on insertion and stacking involved more accurate placement alignment. The task cards show selected DirectAct frames from the approved film; they illustrate the tasks, while the scores cover all trials.

Aggregate evaluation uses 50 trials per task and method: **FlowMatching: 179/200 (89.5%)**, **DirectAct: 177/200 (88.5%)**. Methods have different strengths across individual tasks. The [checkpoint index](CHECKPOINTS.md#selected-publication) lists both Franka policies.

[Source and transformation record](media/web-provenance.json) · [Main page](../README.md)

## 中文说明

主页动图展示四项任务，每项 5 秒。左右画面按动作阶段对齐，均为原速，不能据此比较任务完成时间。完整视频保留了 DirectAct 第一次未抓稳、调整后重新抓取并翻转支架的过程。最后两段为另外两组试验，同时展示主相机和腕相机画面。点击动图可观看原始 1080p、30 帧/秒视频。成功率按每个任务每种方法的全部 50 次试验统计。
