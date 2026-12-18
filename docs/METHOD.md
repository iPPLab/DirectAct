# DirectAct and the comparison formulations

## Research question

Can simple deterministic action-chunk prediction retain control performance while reducing computation inside an existing MoT action expert? The study keeps the conditioning backbone and action-expert architecture and compares generation formulations. Fast-WAM also retains its video-prediction supervision.

DirectAct is the simple formulation under study. Conventional FlowMatching is the reference; Endpoint FM and MeanFlow are dedicated one-pass comparisons. This is not a claim that one-pass generation or direct regression was first introduced here, or that DirectAct wins in every setting.

## The comparison has two levels

1. **Fewer calls with the same FlowMatching weights.** Reducing Euler integration to one step is a deployment change, not a new training formulation. On RoboTwin, one-step FlowMatching integration reaches 79.06% average success versus 91.26% for ten steps.
2. **Different formulations with one call.** We compare separately trained Endpoint FM, MeanFlow, and DirectAct. Endpoint FM is also noise-conditioned residual action regression; DirectAct instead predicts actions from fixed zero content. One forward pass alone does not determine control quality.

Within each model–benchmark comparison, the study shares data, initialization sources, and training budgets. This is not a teacher-distillation or embodied-policy-transfer experiment.

## DirectAct

The input is zero **projected action content**, not merely raw zeros passed through a biased projection. Position and observation/language/state conditions remain. The existing time interface is retained at a fixed zero input, and the output is directly supervised against normalized demonstration actions with MSE or Huber loss.

One forward pass predicts the full chunk. There is no action-noise sampling, velocity integration, learned MASK token, or teacher distillation in this formulation. Training from common initialization sources within a comparison is different from transferring a robot-trained FlowMatching checkpoint into a direct predictor.

Code entry points:

- [Fast-WAM method factory](../packages/fastwam/src/fastwam_tpu/models/factory.py) and [DirectAct implementation](../packages/fastwam/src/fastwam_tpu/models/directact.py).
- [VLA factory](../packages/pi_vla/src/directact_pi/factory.py), which builds one of four methods from shared configuration.
- [Checkpoint recipes](../configs) specify objective, dimensions, H, dtypes, and budget.

## Conditioning through MoT

The diagram shows the inference data path: observations and instruction condition the WM/VLM tower, while noisy actions (FlowMatching) or zero projected action content (DirectAct) enter the action expert. Corresponding transformer layers exchange information through attention; this is not a single final backbone feature passed into a separate decoder. In Fast-WAM, the observation tower is evaluated once and its per-layer K/V are reused. The action expert recomputes its own queries, keys, and values at each FlowMatching step. In the animation, paired K/V slots identify the condition cache; their glow and the attention-path pulses show repeated reads of that cache, rather than repeated backbone forward passes. Model-specific text and state conditioning remains in place.

FlowMatching updates normalized actions as `x_next = x + (sigma_next − sigma) * v(x, t, conditions)`. DirectAct instead outputs the action chunk directly. The homepage heatmaps visualize these operations; the measured success and timing numbers are the fixed paper results.

## What the comparisons test

| Formulation | Input / output | Interpretation |
| --- | --- | --- |
| FlowMatching | Noisy action and sampled time → instantaneous velocity | Iterative generation baseline |
| FlowMatching with one integration step | Same trained checkpoint, one Euler update | Fewer calls without changing the training objective |
| Endpoint FM | Noise at t=1 → noise minus action | Separately trained one-pass denoising; equivalently noise-conditioned residual action regression |
| MeanFlow | Noisy action plus t and h=t−r → interval-average velocity | Separately trained one-pass average-velocity learning |
| DirectAct | Zero projected action content → action chunk | Deterministic direct supervision |

For Endpoint FM, subtracting the predicted velocity from noise gives the action. Its velocity residual and final-action residual differ only by sign, so MSE and symmetric Huber give equivalent residual losses. This makes it an informative comparison with direct regression, rather than just another integration count.

## Time, action, and control interfaces

Prediction horizon H, executed prefix K, and expert call count N are independent. One pass does not mean predicting one physical action. The policy predicts H actions, executes K, then observes and replans.

MeanFlow physical times are normalized to 0–1 in both backends. The VLA additionally scales both time-embedding inputs by 1e−3; Fast-WAM does not apply that input scale. Physical time and embedding-input scale must not be conflated. See the per-checkpoint recipes.

Native action dimensions are 14 for RoboTwin, 7 for LIBERO, and 8 for Franka. The VLA uses original PaliGemma with an interpolated expert, not embodied-pretrained pi05_base. Numerical implementation and precision details are separate from the scientific formulation; [inference](INFERENCE.md) and [training](TRAINING.md) describe those boundaries.
