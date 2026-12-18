# Results and evaluation protocols

The [README](../README.md#results) presents RoboTwin aggregate success, the LIBERO four-suite mean, and real-world Franka success in one table. Bold marks the best score; underlining marks the second. Detailed per-suite tables, training-progress analysis, latency results, and real-robot comparisons belong to the [paper](../CITATION.md).

![RoboTwin success: FlowMatching 91.26%, DirectAct 91.03%, Endpoint FM 88.89%, MeanFlow 79.14%](media/control-comparison.svg)

The code repository keeps execution settings rather than duplicate manuscript tables:

- [Evaluation contracts](../configs/evaluation.json): checkpoint ID, prediction horizon, execution schedule, integration count, and evaluation cohort.
- [Protocols](../configs/protocols.json): RoboTwin Clean/Randomized, LIBERO standard/supplemental states, Franka, and latency measurement.
- [Experiment guide](CONFIGURATION.md): the comparisons and their roles.
- [Checkpoint index](CHECKPOINTS.md): weight identities and publication status.

RoboTwin main results use 66 episodes/task/condition; the homepage averages Clean and Randomized equally (6,600 episodes per method). Franka compares four tasks with 50 trials/task/method (200 total), yielding 179/200 for FlowMatching and 177/200 for DirectAct; untested methods are shown as `/`. Early training-progress nodes use 33 Clean episodes/task; final points reuse historical main results and are not necessarily from the same training run. LIBERO main averages give each suite equal weight: Spatial/Long include separate supplemental states, while Object/Goal use standard states only.

## Learning on RoboTwin

After 15,000 updates, DirectAct reaches 88.24% on Clean and FlowMatching reaches 83.52%. The validation metric uses a fixed window from each of 275 held-out trajectories.

![Validation loss and closed-loop success on RoboTwin](media/analysis.png)

## Multi-route study

[Five tasks, four methods, three training seeds](../multiroute/RESULTS.md) · [Data and paired controls](../multiroute/README.md)

Each policy takes over at a matched branch point after the shared prefix. Keep these results separate from the 50-task benchmark. Run `python3 multiroute/reproduce.py` to audit the main trials and 24-step interventions. Add `--tasks` for individual tasks or `--guidance` to compare short expert prefixes with early replanning.

## Inference timing

Both timings use serial batch-one calls after compilation and warmup. The full-policy timer measures a complete native inference call. The separately compiled expert timer receives precomputed conditioning keys and values. Their ratio to the corresponding FlowMatching timer gives the speedup in each column. Subtracting the two timers cannot isolate the backbone cost in a fused computation.

![Full policy and independently compiled action expert](media/speed-comparison.svg)
