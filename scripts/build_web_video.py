#!/usr/bin/env python3
"""Publish the approved companion video without re-encoding its full timeline.

Usage: python scripts/build_web_video.py docs/media/real-world-demo.mp4
Requires FFmpeg with drawtext and libwebp, ffprobe, DejaVu Sans and Pillow. The source video is identified by SHA-256
in docs/media/web-provenance.json; its raw research path is not published.
"""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from PIL import Image


# Each start time refers to the corresponding half of the full comparison.
# Both views play at 1x. Align task phases rather than comparing wall time.
STARTS = {
    "bracket": (11.2, 14.8),
    "insertion": (43.8, 44.5),
    "basket": (74.9, 74.9),
    "stacking": (94.4, 91.8),
}
CLIP_SECONDS = 5
FPS = 30
WIDTH = 1280
QUALITY = 80


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def probe(path):
    return json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=codec_name,width,height,r_frame_rate,avg_frame_rate,nb_frames,duration:format=duration,size",
        "-of", "json", str(path),
    ]))


def run(args):
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args], check=True)


def video_packet_hash(path):
    output = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v:0", "-c:v", "copy",
        "-f", "hash", "-hash", "sha256", "-",
    ]).decode().strip()
    return output.split("=", 1)[1]


def render_highlights(full, preview):
    inputs, filters, pairs = [], [], []
    for task_index, starts in enumerate(STARTS.values()):
        for side, start in enumerate(starts):
            index = 2 * task_index + side
            # Read a small margin to account for seeks between source frames.
            inputs.extend(["-threads", "2", "-ss", str(start), "-t", str(CLIP_SECONDS + 0.2), "-i", str(full)])
            filters.append(
                f"[{index}:v]crop=iw/2:ih:{side}*iw/2:0,setpts=PTS-STARTPTS,fps={FPS},"
                f"trim=end_frame={CLIP_SECONDS * FPS},settb=1/{FPS},setpts=N[p{index}]"
            )
        pair = f"[task{task_index}]"
        filters.append(f"[p{2 * task_index}][p{2 * task_index + 1}]hstack=inputs=2{pair}")
        pairs.append(pair)
    filters.append(
        "".join(pairs) + f"concat=n={len(pairs)}:v=1:a=0,settb=1/{FPS},setpts=N,"
        "drawtext=font='DejaVu Sans Bold':fontsize=33:fontcolor=0x345F80:"
        "text='10 expert calls per chunk':x=936-text_w:y=201,"
        "drawtext=font='DejaVu Sans Bold':fontsize=33:fontcolor=0xB54A41:"
        "text='1 expert call per chunk':x=1872-text_w:y=201,"
        "drawtext=font='DejaVu Sans':fontsize=32:fontcolor=0x445365:"
        "text='Selected clips aligned by task phase':x=(w-text_w)/2:y=1000,"
        f"scale={WIDTH}:-2:flags=lanczos[out]"
    )
    run([
        *inputs, "-filter_complex_threads", "2", "-filter_complex", ";".join(filters),
        "-map", "[out]", "-r", str(FPS), "-an", "-c:v", "libwebp_anim", "-threads", "2",
        "-quality", str(QUALITY), "-compression_level", "4", "-loop", "0", str(preview),
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    media = Path(__file__).resolve().parents[1] / "docs" / "media"
    provenance_path = media / "web-provenance.json"
    provenance = json.loads(provenance_path.read_text())
    if sha256(args.source) != provenance["video_source"]["sha256"]:
        raise SystemExit("Source differs from the approved companion video.")

    full = media / "real-world-demo.mp4"
    full_options = ["-map", "0:v:0", "-c:v", "copy", "-map_metadata", "-1", "-movflags", "+faststart"]
    if args.source.resolve() != full.resolve():
        run(["-i", str(args.source), *full_options, str(full)])
    meta = probe(full)
    stream = meta["streams"][0]
    source_stream = probe(args.source)["streams"][0]
    for field in ("width", "height", "nb_frames", "r_frame_rate", "avg_frame_rate", "duration"):
        if stream[field] != source_stream[field]:
            raise RuntimeError(f"Full video does not preserve source {field}.")
    packet_hash = video_packet_hash(full)
    if packet_hash != video_packet_hash(args.source):
        raise RuntimeError("The video stream differs from the approved source.")
    run(["-threads", "2", "-i", str(full), "-f", "null", "-"])

    preview = media / "real-world-preview.webp"
    render_highlights(full, preview)
    with Image.open(preview) as image:
        frame_count = image.n_frames
        width, height = image.size
        duration = 0
        for i in range(frame_count):
            image.seek(i)
            image.load()
            duration += image.info["duration"]
    expected_ms = 1000 * CLIP_SECONDS * len(STARTS)
    # WebP merges identical frames on title cards and frozen source views.
    # Validate the timeline, not a constant encoded-frame count.
    if abs(duration - expected_ms) > 100 or frame_count < 2 or (width, height) != (WIDTH, WIDTH * 9 // 16):
        raise RuntimeError(f"Unexpected preview timeline: {frame_count} frames, {duration} ms")

    poster = media / "real-world-poster.jpg"
    run(["-ss", "16", "-i", str(args.source), "-frames:v", "1", "-q:v", "2", "-threads", "1", str(poster)])
    provenance["full_video"] = {
        "file": full.name, "bytes": full.stat().st_size, "sha256": sha256(full),
        "codec": "H.264", "width": stream["width"], "height": stream["height"],
        "fps": 30, "average_frame_rate": stream["avg_frame_rate"],
        "frame_count": int(stream["nb_frames"]),
        "container_duration_seconds": float(meta["format"]["duration"]),
        "encoded_video_packets_sha256": packet_hash,
        "ffmpeg_options": full_options,
        "note": "Original 1080p video stream copied without re-encoding. Source frame timing, all 4882 frames, six sections, labels and 1x playback retained. Container metadata removed and faststart enabled. Video-only source.",
    }
    provenance["loop_preview"] = {
        "file": preview.name, "bytes": preview.stat().st_size, "sha256": sha256(preview),
        "format": "animated WebP", "width": width, "height": height, "sampling_fps": FPS,
        "frame_count": frame_count, "duration_ms": duration, "loop": 0,
        "encoder": {"codec": "libwebp_anim", "quality": QUALITY, "compression_level": 4},
        "source_intervals_seconds": {
            task: {method: [start, round(start + CLIP_SECONDS, 2)]
                   for method, start in zip(("FlowMatching", "DirectAct"), starts)}
            for task, starts in STARTS.items()
        },
        "selection": "Four 5-second excerpts at 1x speed. Each side starts at the corresponding task phase.",
    }
    provenance["poster"] = {
        "file": poster.name, "bytes": poster.stat().st_size, "sha256": sha256(poster),
        "width": stream["width"], "height": stream["height"], "source_seconds": 16,
        "note": "Uncropped original video frame; no added graphics or generated imagery.",
    }
    provenance["reproduction"] = {
        "script": "scripts/build_web_video.py",
        "source_required": "Approved companion video matching video_source.sha256",
        "dependencies": ["FFmpeg with drawtext and libwebp", "ffprobe", "DejaVu Sans", "Pillow"],
    }
    provenance_path.write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps({k: provenance[k] for k in ("full_video", "loop_preview", "poster")}, indent=2))


if __name__ == "__main__":
    main()
