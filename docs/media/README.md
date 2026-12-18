# Website and paper media

## Website media

The [manuscript PDF](overview.pdf) is the static reference. The [source SVG](specs/figure1-source.svg) supplies the layout and measured bars for the animation. The web version adds per-layer projections and a footer for live call counts. [The shared palette](../../scripts/paper_palette.py) follows Figure 1 for method fills and the learning curves for line colors. Small type uses darker shades.

Run `python3 -m unittest discover -s tests -p test_figure.py` after a rebuild to check the source hashes and the twelve bar positions, colors and labels.

- `method-web.webp`: animated paper Figure 1. Observation and instruction prefill the conditioning tower; per-layer K/V condition the action expert. Paired K/V slots mark the cache; the cache frame, active slots and attention path illuminate together on every expert call, indicating a read rather than backbone recomputation. Each Action Expert layer shows Q, K and V, which illuminate together as fresh projections are computed on every call; these action K/V are not cached across denoising rounds. Both towers start with empty slots: condition K/V appear during prefill, then action Q/K/V appear as each layer computes and reset for the next call. FlowMatching predicts a new velocity and updates the action chunk each round; DirectAct predicts it once. The right-hand bar fills reveal measured success and latency endpoints, with the latency ratio preserved within each benchmark. Downward arrows appear after both latency bars finish. FlowMatching success fills follow the relative RoboTwin step-count curve (1/2/4/8/10), while DirectAct fills in one call. This easing is visual only for LIBERO/Franka; their labels and outlines remain final results. `method-web.svg/png` provide a static alternative.
- `specs/method-conditioning.json`: editable cache label and read-pulse timing.
- `specs/method-trajectory.json`: deterministic illustrative heatmap values, not recorded policy predictions. Every update obeys the deployed Euler formula and the RoboTwin shift-5 time grid. Declining correction sizes are chosen for visual clarity, not asserted as a general property of flow matching. Heatmaps use fixed ranges per quantity; the three drawn layer bands stand for repeated transformer layers. Animation phase timing is independent of measured inference time.
- `specs/figure1-source.svg`: approved editable paper Figure 1 source; `specs/method-web.json` and `method-counter-overlay.svg` are the FigureSpec call-counter layer. `specs/method-animation.json` records timing and provenance.
- `speed-comparison.svg/png`: measured full-policy and action-expert latency in explicitly labelled columns, with milliseconds, speed ratios, and percentage time reductions.
- `control-comparison.svg/png`: selected method-level control results in RoboTwin clean and randomized settings.
- `real-world-preview.webp` shows four 5-second clips at 1× speed (1280×720, 30 fps). FlowMatching and DirectAct are aligned by task phase. See the timestamps for each side in the [media record](web-provenance.json).
- `real-world-demo.mp4`: the full selected comparison video, 2 min 43 s, at original 1920×1080 and 30 fps (about 21 MiB). The original video stream is copied without re-encoding, retaining all six sections, labels, and frame timing. The MP4 is optimized for progressive playback. [Scene guide](../DEMO.md).
- `real-world-poster.jpg`: a full-resolution frame from the original video for static previews.

[web-provenance.json](web-provenance.json) records the source, playback duration and output hashes. The demo uses recorded trials; it is not a generated or simulated robot video.

Rebuild the paper-derived animation with `python scripts/build_method_animation.py` (Pillow and system librsvg/cairo). The included FigureSpec overlay is already rendered; use `--figure-renderer /path/to/figure_renderer.py` only to regenerate it from JSON.

The speed and control charts use [web-results.json](web-results.json) and can be rebuilt with `python scripts/render_web_figures.py`. These website charts are separate from the approved paper PDFs below.

To regenerate the web media from the approved source video, run `python3 scripts/build_web_video.py docs/media/real-world-demo.mp4` from the repository root. This requires FFmpeg with drawtext and libwebp, ffprobe, DejaVu Sans and Pillow. The script verifies the source hash and full-video frame timing, then builds the animated preview from recorded frames without interpolation.

## Additional homepage evidence

- `training-cost.svg/png`: measured seconds per training update for FlowMatching, Endpoint FM, MeanFlow and DirectAct; hardware is shown per setting. Percentage reductions use MeanFlow as the denominator.
- `franka-task-results.svg/png`: all four real-robot task scores, with best/second ranks, counts, and differences in percentage points. Selected DirectAct camera frames illustrate tasks; they do not substitute for aggregate outcomes.
- `franka-task-*.jpg` and `specs/franka-task-frames.json`: timestamps and crops from the approved companion film, with SHA-256 provenance. No generated robot imagery.

Rebuild these panels with `python scripts/render_web_evidence.py` (FFmpeg and system librsvg/cairo). All numerical inputs are in `web-results.json`, sourced from the approved complete manuscript. Learning/highlight cohorts remain separate from the main table's supplemental-state and final-checkpoint cohorts.

## Paper figures

- `overview.pdf/png/svg` contains the paper's action-generation diagram, success and cached expert latency. The animated adaptation uses the same benchmark values.
- `analysis.pdf/png/svg` contains the validation curves and closed-loop learning progress on RoboTwin. [Figure provenance](provenance.json) records both PDF digests.
- [Multi-route replays](../../multiroute/README.md) use recorded simulation frames. Rebuild the accelerated preview from the five MP4s with `python3 scripts/build_route_preview.py` and FFmpeg with drawtext and libwebp support. The original robot demonstration is unchanged.
