# Inference boundary

`python scripts/infer.py ID --input inputs.npz --output actions.npz [--native-config configs/native/resolved.yaml]` loads the selected model and returns **normalized** actions. It does not issue robot commands.

FastWAM NPZ keys: `latents` = once-normalized current-frame VAE latents `[B,C,1,h,w]`, `context`/`context_mask` = the official padded UMT5 context, and `proprio` = normalized measured state. Supply a resolved native YAML; the loader rejects incompatible shapes rather than padding to another benchmark. Use the package's existing `FastWAMPolicy` with the matching VAE and normalization stats for the complete camera-to-action policy.

VLA NPZ keys follow OpenPI's processed observation: `state`, `tokenized_prompt`, `tokenized_prompt_mask`, `image/base_0_rgb`, `image/left_wrist_0_rgb`, `image/right_wrist_0_rgb`, and matching `image_mask/NAME`. These are batched 7-dimensional action and 8-dimensional state inputs. `directact_pi.factory` restores the exact selected Config/model tree, including MeanFlow interval parameters. Use OpenPI `Policy` plus the matching quantile normalization and tokenizer for raw camera/state inputs; `evaluation/libero/inputs.py` preserves the evaluated image rotations and simulator action convention.

Deployment uses BF16 parameters and FP32 action denormalization. MeanFlow normalizes physical time and interval length to [0, 1]. The VLA scales both time embedding inputs by 0.001. DirectAct zeros the projected action content and retains position, conditioning and the time-zero embedding.

Bind the matching VAE/stats/tokenizer assets locally using the registry references. Public model/tokenizer downloads must follow upstream access terms; no credentials are stored here.

## Measure latency

Use one saved simulator observation in an NPZ file with no object arrays. Supply the same observation and device for each method. For RoboTwin, provide `canvas` (384 × 320 × 3 uint8), `qpos` (14,) and a scalar Unicode `instruction`. For LIBERO, save the unbatched policy inputs after the [simulator conversion](../evaluation/libero/inputs.py), including a Unicode `prompt`. The two scopes share the same model and observation format.

```bash
for scope in full_policy isolated_cached_action_expert; do
  python3 scripts/benchmark_latency.py --identity fastwam_robotwin_directact \
    --input observation.npz --scope "$scope" --stats "$STATS" \
    --native-config "$CONFIG" --vae "$VAE" --text-model "$TEXT_MODEL" \
    --output "robotwin-$scope.json"
  python3 scripts/benchmark_latency.py --identity pi_vla_libero_directact \
    --input libero.npz --scope "$scope" --stats "$LIBERO_STATS" \
    --tokenizer "$TOKENIZER" --output "libero-$scope.json"
done
```

Bind the checkpoint first or pass `--checkpoint` for the parameter folder. Run each command in its own model environment. Change the identity and output name for each method. Use `--calls 10` to check the setup before collecting 10,000 calls. The timer synchronizes at each call boundary and excludes 20 warmups, compilation, loading, transport and simulation.

Full policy uses the server's observation-to-action callable, including host processing and Fast-WAM's warm instruction cache. Expert-only timing starts after conditioning K/V preparation and includes all action updates. The two paths compile separately. Independent timings cannot identify an exact fraction of a fused full-policy call. The CLI repeats one observation for a local benchmark. Matching the reported averages also requires the original observation mix, runtime, hardware and load.
