"""Compile the five logged RoboTwin replays into a compact README loop (FFmpeg)."""

import hashlib
import json
from pathlib import Path
import subprocess

MEDIA = Path(__file__).resolve().parents[1] / "multiroute/media"
TASKS = [
    ("stack_blocks_two", "Stack blocks"),
    ("place_cans_plasticbox", "Box the cans"),
    ("place_bread_basket", "Basket the bread"),
    ("blocks_ranking_rgb", "Order blocks"),
    ("move_pillbottle_pad", "Bottle on pad"),
]


def render():
    args = ["ffmpeg", "-v", "error", "-y"]
    filters = []
    for i, (task, title) in enumerate(TASKS):
        video = str(MEDIA / (task + ".mp4"))
        args.extend(["-threads", "2", "-i", video])
        duration = float(
            subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "csv=p=0",
                    video,
                ]
            )
        )
        # Use one time base for all three views of the same physical rollout.
        panel = (
            f"[{i}:v]settb=AVTB,setpts=PTS*4.8/{duration},fps=24,"
            "tpad=stop_mode=clone:stop_duration=1,trim=end_frame=132,"
            "scale=1440:540:flags=lanczos,pad=1440:646:0:106:color=0x142132"
        )
        for x, y, size, color, label in [
            (27, 18, 33, "white", f"0{i + 1}  /  {title}"),
            (27, 64, 26, "0x9DC6FF", "Route A"),
            (507, 64, 26, "0xFFD494", "Mean action"),
            (987, 64, 26, "0x8DDBCE", "Route B"),
        ]:
            panel += f",drawtext=font=DejaVuSans:fontsize={size}:x={x}:y={y}:fontcolor={color}:text='{label}'"
        filters.append(panel + f"[p{i}]")
    filters.append(
        "".join(f"[p{i}]" for i in range(len(TASKS))) + f"concat=n={len(TASKS)}:v=1:a=0,format=yuv420p[out]"
    )
    subprocess.run(
        args
        + [
            "-filter_complex_threads",
            "2",
            "-filter_complex",
            ";".join(filters),
            "-map",
            "[out]",
            "-loop",
            "0",
            "-c:v",
            "libwebp_anim",
            "-quality",
            "86",
            str(MEDIA / "routes.webp"),
        ],
        check=True,
    )

    preview = MEDIA / "routes.webp"
    manifest = MEDIA / "provenance.json"
    data = json.loads(manifest.read_text())
    entry = next(record for record in data["records"] if record["file"] == preview.name)
    entry.update(
        bytes=preview.stat().st_size,
        sha256=hashlib.sha256(preview.read_bytes()).hexdigest(),
        width=1440,
        height=646,
        fps=24,
        source_panel_width=960,
    )
    manifest.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    render()
