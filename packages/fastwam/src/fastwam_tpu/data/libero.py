"""Lossless decoded LIBERO pixels and aligned action/state windows.

The frozen manifest lists original LeRobot2.1 videos plus compact action/state
arrays. No latent caching, JPEG recompression, action differencing or episode
boundary crossing. Every original frame is an eligible start, including the
last frame, matching upstream MultiDataset.num_frames.
"""

import concurrent.futures
import hashlib
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .canvas import resize_bilinear_aa
from .pool import open_filesystem


class MinMax:
    def __init__(self, lo, hi):
        lo, hi = np.asarray(lo, np.float32), np.asarray(hi, np.float32)
        if lo.ndim != 1 or lo.shape != hi.shape or not np.isfinite([lo, hi]).all() or (hi < lo).any():
            raise ValueError("Invalid min/max statistics")
        span = hi - lo
        constant = span < np.float32(1e-4)
        span = span.copy()
        span[constant] = 2
        self.scale = np.float32(2) / span
        self.offset = np.float32(-1) - self.scale * lo
        self.offset[constant] = -lo[constant]
        self.dim = len(lo)

    def forward(self, x):
        x = np.asarray(x, np.float32)
        if x.shape[-1] != self.dim:
            raise ValueError("Normalization dimension mismatch")
        return np.clip(x * self.scale + self.offset, -5.0, 5.0)

    def backward(self, x):
        return (np.asarray(x, np.float32) - self.offset) / self.scale


def window_indices(start, length):
    if not 0 <= start < length:
        raise ValueError("Invalid window start")
    a = start + np.arange(32)
    v = start + np.arange(0, 33, 4)
    return np.minimum(a, length - 1), a >= length, np.minimum(v, length - 1), v >= length


def canvas_frame(rgb):
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError("Expected decoded RGB uint8 frame")
    return resize_bilinear_aa(rgb.astype(np.float32) / np.float32(255), 224, 224) * 2 - 1


class LiberoDataset:
    def __init__(
        self,
        prefix,
        *,
        stats_blob,
        text_dir,
        fs=None,
        split="train",
        num_frames=33,
        action_video_freq_ratio=4,
        video_size=(224, 448),
        action_shift=0,
        source_color_order="rgb",
        context_len=128,
        val_set_proportion=0.0,
        task_filter=None,
        **kwargs,
    ):
        if (
            split,
            num_frames,
            action_video_freq_ratio,
            tuple(video_size),
            action_shift,
            source_color_order,
            context_len,
            val_set_proportion,
            task_filter,
        ) != ("train", 33, 4, (224, 448), 0, "rgb", 128, 0.0, None):
            raise ValueError("Unsupported LIBERO dataset contract")
        self.fs = fs or open_filesystem(prefix)
        self.prefix = prefix.removeprefix("gs://").rstrip("/")
        self.local = not prefix.startswith("gs://")
        self.manifest = json.loads(self.fs.cat_file(self.prefix + "/manifest.json"))
        check = {k: v for k, v in self.manifest.items() if k != "identity_sha256"}
        digest = hashlib.sha256(json.dumps(check, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        if digest != self.manifest["identity_sha256"]:
            raise ValueError("Manifest integrity mismatch")
        if self.manifest["format"] != "libero-episodes-v1" or self.manifest["suite"] not in (
            "libero_spatial",
            "libero40",
        ):
            raise ValueError("Wrong LIBERO suite")
        self.episodes = self.manifest["episodes"]
        # Derived train/validation manifests may reference the original immutable
        # episode assets without copying several GB of identical videos.
        asset_prefix = self.manifest.get("asset_prefix", prefix)
        self.asset_local = not asset_prefix.startswith("gs://")
        self.asset_prefix = asset_prefix.removeprefix("gs://").rstrip("/")
        self.asset_fs = self.fs if asset_prefix == prefix else open_filesystem(asset_prefix)
        self.identity = digest
        self.index = SimpleNamespace(num_windows=sum(x["length"] for x in self.episodes), fingerprint=digest)
        if self.index.num_windows != self.manifest["num_frames"]:
            raise ValueError("Frame count mismatch")
        stats = json.loads(stats_blob)
        if stats["manifest_sha256"] != digest:
            raise ValueError("Stats belong to different training data")
        self.action_norm = MinMax(stats["action"]["min"], stats["action"]["max"])
        self.state_norm = MinMax(stats["state"]["min"], stats["state"]["max"])
        if self.action_norm.dim != 7 or self.state_norm.dim != 8:
            raise ValueError("LIBERO action7/state8 required")
        text_prefix = text_dir.removeprefix("gs://").rstrip("/")
        meta = json.loads(self.fs.cat_file(text_prefix + "/meta.json"))
        self.text = np.load(io.BytesIO(self.fs.cat_file(text_prefix + "/embeddings.npy")), allow_pickle=False)
        if meta["tasks"] != self.manifest["tasks"] or self.text.shape != (len(meta["tasks"]), 128, 4096):
            raise ValueError("Text cache task/shape mismatch")
        if not np.isfinite(self.text).all():
            raise ValueError("Invalid text cache")
        if hashlib.sha256(self.text.tobytes()).hexdigest() != meta["tensor_sha256"]:
            raise ValueError("Text cache integrity mismatch")
        if meta["manifest_sha256"] != digest:
            raise ValueError("Text cache belongs to different training data")
        self.task_ids = {t: i for i, t in enumerate(meta["tasks"])}
        self.sample_order = None
        self.host_id, self.n_hosts = kwargs.get("host_id", 0), kwargs.get("n_hosts", 1)
        if self.manifest["suite"] == "libero40":
            raw_order = self.fs.cat_file(text_prefix + "/sample_order.npy")
            if hashlib.sha256(raw_order).hexdigest() != meta["sample_order_sha256"]:
                raise ValueError("Frozen sampling order changed")
            self.sample_order = np.load(io.BytesIO(raw_order), allow_pickle=False)
            if self.sample_order.shape != (20000, 128) or self.sample_order.max() >= self.index.num_windows:
                raise ValueError("Sampling order does not match the manifest")
        self.cache = Path(os.environ.get("FASTWAM_LIBERO_CACHE", "/tmp/directact-libero-cache")) / self.manifest.get("asset_identity_sha256", digest)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.frames = []
        self.arrays = []
        self.video_paths = []
        self.window_pool = None
        self._step = 0
        self.ends = np.cumsum([e["length"] for e in self.episodes])
        self.starts = np.concatenate([[0], self.ends[:-1]])

    def data_spec(self):
        return dict(
            benchmark="libero",
            suite=self.manifest["suite"],
            manifest_sha256=self.identity,
            episodes=len(self.episodes),
            windows=self.index.num_windows,
            tasks=len(self.manifest["tasks"]),
            action_alignment="observation[t] -> action[t:t+32]",
            padding="replicate image/state/gripper; zero padded delta6 before normalization",
            sampling="official frozen epoch permutation/even batch order"
            if self.sample_order is not None
            else "uniform over all frame starts, deterministic per optimizer step/micro",
            image_transform="PyAV RGB; float32 antialiased resize224; horizontal; [-1,1]",
            normalization="all released training suites min/max, clamp+-5; no validation fitting"
            if self.manifest["suite"] == "libero40"
            else "training Spatial min/max, clamp+-5; no validation fitting",
            action_horizon=32,
            execution_horizon=10,
            text="official template, cached zero-padded UMT5",
            decode_mode="PTS-indexed original MP4 windows"
            if self.manifest["suite"] == "libero40"
            else "preloaded exact float32 pixels",
        )

    def seek(self, step):
        self._step = int(step)
        return self

    def _asset(self, row):
        path = (Path(self.asset_prefix) if self.asset_local else self.cache) / row["path"]
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_suffix(path.suffix + ".partial")
            self.asset_fs.get_file(self.asset_prefix + "/" + row["path"], str(temp))
            temp.replace(path)
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if digest != row["sha256"]:
            raise ValueError("Asset SHA256 mismatch: " + row["path"])
        return path

    def _decode(self, e):
        import av

        with np.load(self._asset(e["arrays"]), allow_pickle=False) as loaded:
            arrays = {key: loaded[key] for key in ("action", "state")}
        if arrays["action"].shape != (e["length"], 7) or arrays["state"].shape != (e["length"], 8):
            raise ValueError("Episode array dimensions mismatch")
        if not np.isfinite(arrays["action"]).all() or not np.isfinite(arrays["state"]).all():
            raise ValueError("Nonfinite episode arrays")
        pixels = np.empty((e["length"], 224, 448, 3), np.float32)
        for camera, asset in enumerate(e["videos"]):
            with av.open(str(self._asset(asset))) as stream:
                stream.streams.video[0].thread_count = 1
                count = 0
                for frame in stream.decode(video=0):
                    if count >= e["length"]:
                        raise ValueError("Video longer than action episode")
                    pixels[count, :, camera * 224 : (camera + 1) * 224] = canvas_frame(
                        frame.to_ndarray(format="rgb24")
                    )
                    count += 1
                if count != e["length"]:
                    raise ValueError("Video shorter than action episode")
        return pixels, dict(action=arrays["action"], state=arrays["state"])

    def _prepare_window_episode(self, episode):
        with np.load(self._asset(episode["arrays"]), allow_pickle=False) as data:
            arrays = {key: data[key] for key in ("action", "state")}
        if arrays["action"].shape != (episode["length"], 7) or arrays["state"].shape != (
            episode["length"],
            8,
        ):
            raise ValueError("Episode shape mismatch")
        if not all(np.isfinite(a).all() for a in arrays.values()):
            raise ValueError("Nonfinite episode")
        return arrays, [self._asset(v) for v in episode["videos"]]

    def _window_pixels(self, episode_id, start):
        import av

        episode = self.episodes[episode_id]
        indices = window_indices(start, episode["length"])[2]
        wanted = set(indices.tolist())
        pixels = np.empty((9, 224, 448, 3), np.float32)
        fps = self.manifest["fps"]
        for camera, path in enumerate(self.video_paths[episode_id]):
            found = {}
            with av.open(str(path)) as container:
                stream = container.streams.video[0]
                stream.thread_count = 1
                origin = stream.start_time or 0
                container.seek(
                    origin + int(start / fps / stream.time_base),
                    stream=stream,
                    backward=True,
                    any_frame=False,
                )
                for frame in container.decode(video=0):
                    position = (frame.pts - origin) * float(stream.time_base) * fps
                    index = round(position)
                    if abs(position - index) > 1e-3:
                        raise ValueError("Video PTS not on the frozen frame grid")
                    if index in wanted:
                        found[index] = canvas_frame(frame.to_ndarray(format="rgb24"))
                    if index >= indices[-1]:
                        break
            if set(found) != wanted:
                raise ValueError("Seek did not recover all requested video frames")
            pixels[:, :, camera * 224 : (camera + 1) * 224] = np.stack([found[i] for i in indices])
        return pixels

    def start(self):
        if self.manifest["suite"] == "libero40":
            print(
                f"[libero] caching compressed MP4 assets for {len(self.episodes)} episodes; "
                "exact float32 decoding of requested9-frame windows",
                flush=True,
            )
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
                for i, (arrays, paths) in enumerate(pool.map(self._prepare_window_episode, self.episodes)):
                    self.arrays.append(arrays)
                    self.video_paths.append(paths)
                    if (i + 1) % 100 == 0:
                        print(f"[libero] assets{i + 1}/{len(self.episodes)}", flush=True)
            self.window_pool = concurrent.futures.ThreadPoolExecutor(max_workers=8)
            return self
        # Avoid repeating random video
        # seeks per window: cache exact float32 resized pixels once on the host.
        mem = {
            line.split(":")[0]: int(line.split()[1]) * 1024
            for line in Path("/proc/meminfo").read_text().splitlines()
            if line.startswith("MemAvailable:")
        }
        required = self.index.num_windows * 224 * 448 * 3 * 4
        if required > mem["MemAvailable"] * 0.7:
            raise MemoryError(
                f"LIBERO decoded cache needs{required / 2**30:.1f}GiB; insufficient free host RAM"
            )
        print(
            f"[libero] preloading {len(self.episodes)} episodes, "
            f"{required / 2**30:.1f} GiB exact float32 RGB cache",
            flush=True,
        )
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            for i, (pixels, arrays) in enumerate(pool.map(self._decode, self.episodes)):
                self.frames.append(pixels)
                self.arrays.append(arrays)
                if (i + 1) % 25 == 0:
                    print(f"[libero] decoded{i + 1}/{len(self.episodes)}", flush=True)
        return self

    def close(self):
        if getattr(self, "window_pool", None) is not None:
            self.window_pool.shutdown(wait=True)
        self.frames.clear()
        self.arrays.clear()
        if hasattr(self, "video_paths"):
            self.video_paths.clear()

    def sample_batch(self, rng, batch_size, **kwargs):
        if getattr(self, "sample_order", None) is None:
            draws = rng.integers(self.index.num_windows, size=batch_size)
        else:
            micro = batch_size * self.n_hosts
            accum = 128 // micro
            if micro * accum != 128:
                raise ValueError("Global micro must divide128")
            step, j = divmod(self._step, accum)
            offset = j * micro + self.host_id * batch_size
            draws = self.sample_order[step, offset : offset + batch_size]
        eid = np.searchsorted(self.ends, draws, side="right")
        starts = draws - self.starts[eid]
        batch = dict(
            video=[], action=[], raw_action=[], proprio=[], context=[], image_is_pad=[], action_is_pad=[]
        )
        instructions = []
        pixel_windows = (
            self.window_pool.map(self._window_pixels, eid, starts)
            if getattr(self, "window_pool", None)
            else [None] * batch_size
        )
        for ep, start, pixels in zip(eid, starts, pixel_windows):
            e = self.episodes[ep]
            arrays = self.arrays[ep]
            ai, ap, vi, vp = window_indices(int(start), e["length"])
            action = arrays["action"][ai].copy()
            action[ap, :6] = 0
            pixels = self.frames[ep][vi] if pixels is None else pixels
            batch["video"].append(pixels.transpose(3, 0, 1, 2))
            batch["raw_action"].append(action)
            batch["action"].append(self.action_norm.forward(action))
            si = np.minimum(start + np.arange(33), e["length"] - 1)
            batch["proprio"].append(self.state_norm.forward(arrays["state"][si]))
            batch["context"].append(self.text[self.task_ids[e["task"]]])
            batch["image_is_pad"].append(vp)
            batch["action_is_pad"].append(ap)
            instructions.append(e["task"])
        self._step += 1
        out = {k: np.stack(v) for k, v in batch.items()}
        out.update(
            context_mask=np.ones((batch_size, 128), bool),
            episode_id=eid,
            window_start=starts,
            instructions=instructions,
        )
        return out
