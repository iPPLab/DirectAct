[← DirectAct](../README.md)

# Multi-route demonstrations in RoboTwin

**Does the robot see multiple routes across scenes, or from the very same observation?** The five recipes separate these cases. The controlled study uses five tasks and its own training and evaluation data. The 50-task RoboTwin benchmark is reported separately.

## All five tasks

[Success by task, domain and recipe](RESULTS.md) · [Download dataset](https://huggingface.co/datasets/ipplab/DirectAct-MultiRoute) · [Data format and sampling](DATASET.md) · [Raw trial outcomes](results/main.csv)

![Five expert replays, with mean commands in the center](media/routes.webp)

| Replay | Route A | Route B | Mean action |
|:--|:--|:--|:--|
| [Cans in box](media/place_cans_plasticbox.mp4) | Left of obstacle | Right of obstacle | Failure |
| [Bread in basket](media/place_bread_basket.mp4) | Left hand places first | Right hand places first | Failure |
| [Block stacking](media/stack_blocks_two.mp4) | Left hand grasps green | Right hand grasps green | Failure |
| [Color block ordering](media/blocks_ranking_rgb.mp4) | Place red, green, blue | Place blue, green, red | Failure |
| [Bottle on pad](media/move_pillbottle_pad.mp4) | Left waypoint | Right waypoint | Success |

One illustrative scene per task. Both experts succeed in each example. Each MP4 shows A, mean and B from left to right at 12 targets per second. The animated preview compresses each task to the same duration. Neither playback speed indicates real robot timing.

## Inspect a pair

In the example below, either arm can pick up the green block. Averaging the joint and gripper commands leaves both hands short of a successful grasp.

| Expert sequence | Branch point | Grasp | Final state |
|:--|:--:|:--:|:--:|
| A · left hand | ![A start](media/stack-a-0.jpg) | ![Left hand](media/stack-a-1.jpg) | ![A success](media/stack-a-2.jpg) |
| (A+B)/2 | ![Mean start](media/stack-mean-0.jpg) | ![Missed grasp](media/stack-mean-1.jpg) | ![Mean failure](media/stack-mean-2.jpg) |
| B · right hand | ![B start](media/stack-b-0.jpg) | ![Right hand](media/stack-b-1.jpg) | ![B success](media/stack-b-2.jpg) |

These are open-loop expert replays. They illustrate what action averaging can do. They do not establish that a policy predicted the exact midpoint.

<details>
<summary><b>A contrasting example where averaging works</b></summary>

| Bottle on pad | Start | Transfer | Final state |
|:--|:--:|:--:|:--:|
| A | ![A start](media/pill-a-0.jpg) | ![A transfer](media/pill-a-1.jpg) | ![A end](media/pill-a-2.jpg) |
| (A+B)/2 | ![Mean start](media/pill-mean-0.jpg) | ![Mean transfer](media/pill-mean-1.jpg) | ![Mean end](media/pill-mean-2.jpg) |
| B | ![B start](media/pill-b-0.jpg) | ![B transfer](media/pill-b-1.jpg) | ![B end](media/pill-b-2.jpg) |

</details>

Left and right for detours and waypoints are relative to the start-to-goal direction. For full open-loop replay, align by control step and hold the shorter demonstration's last command until both end.

## Training pool and recipes

For each task in each domain, 200 scenes have an A1/B1 pair. A fixed subset of 100 also has an A2/B2 pair. This yields 6,000 demonstrations across 2,000 scenes. Each recipe selects 2,000 demonstrations, with 200 per task per domain. Their union contains 4,500 unique demonstrations.

| Recipe | Scenes per task per domain | A/B | Demonstrations |
|:--|--:|:--:|:--|
| 1 | 200 | 100/0 | A1 in every scene |
| 2 | 200 | 75/25 | A1 in 150 scenes and B1 in 50 |
| 3 | 200 | 50/50 | A1 in 100 scenes and B1 in 100 |
| 4 | 100 | 50/50 | A1 and B1 in every scene |
| 5 | 100 | 50/50 | A1 and A2 in 50 scenes, B1 and B2 in 50 |

Compare **4 and 5** to hold scene identity and coverage fixed. A2 and B2 are separately generated demonstrations of the same route. Comparing 3 and 4 also changes scene coverage.

The policy learns from the branch onward. Half the training windows are anchored at the branch. The other half sample along the selected route. Fast-WAM predicts 32 actions of 14 dimensions and executes 24 before replanning. Each model trains for 6,006 updates with effective batch 1,024.

- [Training index](manifests/train_pool.csv) includes the generation seed, scene slot, route, replicate, frame count, file SHA-256 and five membership indicators.
- [Validation index](manifests/validation.csv) includes 25 separate Clean scenes with both routes, 50 demonstrations total. Scene slots are local to a split.
- [Task instructions](manifests/tasks.csv) are shared across routes. Route labels are metadata and must stay out of the policy input.

## Recompute the two result tables

Run from the project root using Python 3.10 or later.

```bash
python3 multiroute/reproduce.py
python3 multiroute/reproduce.py --tasks
python3 multiroute/reproduce.py --guidance
```

[Main trials](results/main.csv) cover five recipes, four methods and three training seeds (42, 43, 44). All 60 models share the same 660 scenes, 66 per task per domain. We replay the common expert actions before handing control to the policy at the branch. Each seed's score averages Clean and Randomized equally. We then report the mean and sample standard deviation across seeds.

[Short prefixes](results/short_prefix.csv) compare FlowMatching and DirectAct in Recipes 3–5. Each row matches the same method, scene and training seed in the 24-step records. At 6 and 12 steps we compare executing the policy’s own prefix with executing expert A or B, then replan from the new observation. Both conditions return to 24-step execution after the first replan. At 3 steps only expert guidance was measured. The `--guidance` report averages the two expert outcomes and computes differences before rounding.

[Prefix trials](results/prefix24.csv) cover Recipes 3–5 on a shared subset of 200 scenes, 20 per task per domain. The script matches each unassisted outcome to the main trials. The 7,200 matched rows each include three additional outcomes, for 21,600 interventions. Each intervention executes 24 expert A, expert B or elementwise midpoint commands, then returns control to the policy with a fresh observation. Expert success averages the outcomes of separate A and B trials. Midpoint success comes from executing the averaged commands.

![Distances from the action prefix to the midpoint and nearest expert](media/figure5.png)

The included files support recomputation from recorded outcomes. New training and simulation require the trajectory files, scene restoration assets and simulator environment. See [asset requirements](DATASET.md) for the expected layout and reproduction limits.
