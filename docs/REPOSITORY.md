# Project structure

DirectAct is a standalone implementation of four action-generation methods. The paper summarizes the research evidence; this project provides the code, main configurations and execution details.

```text
configs/
  robotwin/             # four Fast-WAM methods
  libero/               # four π-style VLA methods
  franka/               # FlowMatching and DirectAct
  native/               # Fast-WAM asset/runtime templates
  runtime/              # VLA asset/runtime template
multiroute/             # five-task controlled study
  manifests/            # demonstration selection and split indices
  results/              # matched trial outcomes
  media/                # five expert replay comparisons
packages/
  fastwam/src/fastwam_tpu/
    models/             # architectures and method construction
    data/               # benchmark-specific processing
    inference/          # model loading and policy interface
    training/           # updates, diagnostics and recovery
  pi_vla/src/directact_pi/
    methods/            # FlowMatching, DirectAct, Endpoint FM, MeanFlow
    config.py           # shared model interface
    data.py             # shared LIBERO data pipeline
    training.py         # shared training/recovery loop
    training_kernel.py  # shared optimizer update
  common/               # dependency-free configuration lookup
scripts/                # discover, train, infer, evaluate and export
evaluation/            # benchmark interfaces and scene manifests
envs/                  # separate, locked backend environments
docs/                  # usage guides, model cards and project media
third_party/           # upstream source and required notices
project.json           # project identity and optional public paper URL
```

The `paper/` runtime package has been removed; model code does not depend on manuscript files. Main recipes are the public defaults. Adjust configuration fields for new experiments instead of copying model implementations. Intermediate learning checkpoints, H/K grids, historical schedules, internal logs and manuscript source remain outside the release.

See [configuration](CONFIGURATION.md), [training](TRAINING.md), and [publication](RELEASING.md). [Model weights](CHECKPOINTS.md) and [multi-route records](../multiroute/README.md) have separate release scopes; no weights or recovery state belong in Git.
