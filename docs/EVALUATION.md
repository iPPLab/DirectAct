# Evaluate a released policy

The evaluator separates the model environment from the simulator environment. Each scene runs in a fresh simulator subprocess; errors/timeouts are recorded separately, and the next scene can continue. Results resume from an output directory without repeating completed episodes. Videos are disabled.

**Validation scope:** protocol checks and CPU integration tests are included. These packaged adapters still require a full-weight, rendered-scene acceptance run on the target GPU/simulator stack before claiming reproduction of the table. They do not launch our lab's private scheduler.

## LIBERO

Install the benchmark and its assets following [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO). Use a separate simulator environment with NumPy, Pillow, OpenPI-client (editable `third_party/openpi_client`), robosuite and LIBERO. Select a working headless MuJoCo renderer for your machine.

Start one model server in the backend environment:

```bash
CUDA_VISIBLE_DEVICES=0 envs/pi_vla/.venv/bin/python scripts/serve_policy.py \
  pi_vla_libero_directact --checkpoint checkpoints/libero/directact \
  --stats assets/pi_vla/libero_stats --tokenizer assets/pi_vla/tokenizer.model
```

Run the evaluator using the simulator's Python:

```bash
/path/to/sim/bin/python scripts/evaluate.py libero_directact --execute \
  --output runs/libero-directact --server http://127.0.0.1:8765
```

The manifest contains 2,000 standard episodes and 1,000 separate Spatial/Long supplemental episodes. State, instruction, seed42, 30 settling steps, 256px renders, 180-degree image rotation, 7D action convention and 400/700 control-step limits follow the evaluated interface. Standard and supplemental scores remain separate in `summary.json`; average suite rates, not episode counts, for the four-suite macro score.

The policy resets its RNG to key0 **per episode**. The server intentionally accepts one active simulator worker. To run concurrently, start independent servers on different ports and use `--num-shards N --shard-index i` with a separate output directory per shard. Do not share one mutable policy RNG across concurrent episodes.

## RoboTwin

The [RoboTwin guide](../evaluation/robotwin/README.md) specifies the pinned upstream client. Start the model server:

```bash
CUDA_VISIBLE_DEVICES=0 envs/fastwam/.venv/bin/python scripts/serve_policy.py \
  fastwam_robotwin_directact --checkpoint checkpoints/robotwin/directact \
  --native-config /path/to/resolved-robotwin.yaml \
  --stats assets/fastwam/robotwin_stats.json --vae assets/fastwam/vae \
  --text-model /path/to/Wan-model-with-tokenizer-and-text_encoder
```

Then, from the simulator environment:

```bash
/path/to/sim/bin/python scripts/evaluate.py robotwin_directact --execute \
  --robotwin-root /path/to/RoboTwin \
  --robotwin-client /path/to/FastWAM-JAX/eval/rt_client/script/eval_policy_client.py \
  --output runs/robotwin-directact
```

Select the experiment whose `checkpoint_id` matches the model server identity. FlowMatching supports `--inference-steps` on **both** commands; this changes integration count, not weights. The four main recipes retain their configured inference counts by default.

Each condition contains 50 tasks × 66 exact scene slots. The adapter verifies the initial RGB canvas and qpos against archived hashes before sending the first action. A mismatch is an evaluation error, never a low policy score. It does not select alternative seeds according to expert or policy outcomes.

## Outputs and recovery

`protocol.json` locks checkpoint metadata and the selected cases. Its runtime fingerprint uses the local path, file sizes and modification times; verify downloaded tensor checksums separately with `scripts/checkpoints.py verify --full` before serving a policy. `results/` stores one result per case; `logs/` holds simulator diagnostics; `summary.json` shows completed/expected episodes, errors and success rates over valid episodes. A partial score is explicitly marked incomplete. `--retry-errors` retries failed infrastructure cases on a later invocation; normal failed-policy episodes are complete results and are not retried.

Use `--limit 1` for initial setup checks, `--task NAME` for diagnosis, and `--timeout SECONDS` to bound a stuck scene. These subsets are not full-cohort results. Output directories cannot be reused for another protocol. RPC latency includes observation transport and preprocessing; it is not the isolated action-expert timing used in latency figures.

Franka execution stays outside this simulator launcher. Its model card documents the action interface; real-robot deployment needs controller-specific checks and supervision.
