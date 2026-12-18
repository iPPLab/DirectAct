"""30Hz TWP4, distinct state/command, native8 and original JPEGs.

Near-equal global window strata cover all407143 starts. Each host caches only
its compressed episodes, without changing command timing or quality weights.
"""

import concurrent.futures
import hashlib
import io
import json
import mmap
import os
from pathlib import Path
import struct
from types import SimpleNamespace
import numpy as np
from PIL import Image
from fastwam_tpu.data.canvas import resize_bilinear_aa
from fastwam_tpu.data.normalize import Normalizer
from fastwam_tpu.data.pool import open_filesystem

MANIFEST_SHA = "6041f50aac2106215a13775cbf0b6929aa0c408e92d14422e8c83a502c97eb65"


def window_indices(start, length):
    if not 0 <= start < length:
        raise ValueError("Invalid episode start")
    a = start + np.arange(32)
    v = start + np.arange(0, 33, 4)
    return np.minimum(a, length - 1), a >= length, np.minimum(v, length - 1), v >= length


def canvas_frame(main, wrist):
    views = []
    for rgb in (main, wrist):
        if rgb.dtype != np.uint8 or rgb.shape != (480, 640, 3):
            raise ValueError("Expected RGB640x480")
        views.append(resize_bilinear_aa(rgb.astype(np.float32) / np.float32(255), 224, 224) * 2 - 1)
    return np.concatenate(views, axis=1)


class Episode:
    def __init__(self, path, row):
        self.file = Path(path).open("rb")
        self.raw = mmap.mmap(self.file.fileno(), 0, access=mmap.ACCESS_READ)
        raw = self.raw
        ver, ns, eid, n, nc, ad, sd, tr, tl, td = struct.unpack("<10I", raw[4:44])
        if (raw[:4], ver, eid, n, nc, ad, sd, tr, tl, td) != (
            b"TWP4",
            4,
            row["episode_index"],
            row["frames"],
            2,
            8,
            8,
            0,
            0,
            0,
        ):
            raise ValueError("TWP4 geometry/identity changed")
        sec = {
            tag: (off, size)
            for tag, off, size in (struct.unpack("<IQQ", raw[44 + k * 20 : 64 + k * 20]) for k in range(ns))
        }
        if set(sec) != {8, 7, 2, 9, 1, 4}:
            raise ValueError("TWP4 sections changed")
        meta = json.loads(raw[sec[8][0] : sum(sec[8])])
        if not all(row.get(k) == v for k, v in meta.items()):
            raise ValueError("Metadata/manifest mismatch")
        if sec[7][1] != n * 32 or sec[2][1] != n * 32 or sec[9][1] != n * 8 or sec[1][1] != n * 8:
            raise ValueError("Section length mismatch")
        self.state = np.frombuffer(raw, dtype="<f4", count=n * 8, offset=sec[7][0]).reshape(n, 8).copy()
        self.action = np.frombuffer(raw, dtype="<f4", count=n * 8, offset=sec[2][0]).reshape(n, 8).copy()
        stamp = np.frombuffer(raw, dtype="<f8", count=n, offset=sec[9][0]).copy()
        lengths = np.frombuffer(raw, dtype="<i4", count=n * 2, offset=sec[1][0]).copy()
        if (
            not np.isfinite(self.state).all()
            or not np.isfinite(self.action).all()
            or not np.isfinite(stamp).all()
            or not np.all(np.diff(stamp) > 0)
            or not np.all((self.action[:, -1] == 0) | (self.action[:, -1] == 1))
            or not np.all(lengths > 0)
            or int(lengths.sum()) != sec[4][1]
            or sum(sec[4]) != row["bytes"]
            or len(raw) != row["bytes"]
        ):
            raise ValueError("Invalid TWP4 values/payload")
        self.offset = sec[4][0]
        self.cumulative = np.concatenate([[0], np.cumsum(lengths, dtype=np.int64)])

    def image(self, frame, camera):
        k = int(frame) * 2 + camera
        a, b = self.cumulative[k : k + 2] + self.offset
        with Image.open(io.BytesIO(self.raw[int(a) : int(b)])) as im:
            if im.mode != "RGB" or im.size != (640, 480):
                raise ValueError("Unexpected JPEG")
            return np.asarray(im)

    def close(self):
        self.raw.close()
        self.file.close()


class FrankaDataset:
    def __init__(
        self,
        prefix,
        *,
        stats_blob,
        text_dir,
        fs=None,
        host_id=0,
        n_hosts=1,
        split="train",
        num_frames=33,
        action_video_freq_ratio=4,
        video_size=(224, 448),
        action_shift=0,
        source_color_order="rgb",
        context_len=128,
        val_set_proportion=0,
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
        ) != ("train", 33, 4, (224, 448), 0, "rgb", 128, 0, None):
            raise ValueError("Franka data contract changed")
        self.fs = fs or open_filesystem(prefix)
        self.local = not prefix.startswith("gs://")
        self.prefix = prefix.removeprefix("gs://").rstrip("/")
        manifest = self.fs.cat_file(self.prefix + "/manifest.jsonl")
        self.identity = hashlib.sha256(manifest).hexdigest()
        complete = json.loads(self.fs.cat_file(self.prefix + "/COMPLETE.json"))
        spec = json.loads(self.fs.cat_file(self.prefix + "/spec.json"))
        if self.identity != complete["manifest_sha256"] or self.identity != MANIFEST_SHA:
            raise ValueError("Frozen manifest changed")
        if (spec["format"], spec["fps"], spec["action_dim"], spec["state_dim"], spec["action_shift"]) != (
            "RPL-TWP4",
            30,
            8,
            8,
            0,
        ):
            raise ValueError("Source spec changed")
        self.episodes = [json.loads(s) for s in manifest.splitlines() if s.strip()]
        if len(self.episodes) != 1000 or any(
            e["split"] != "train" or e["quality_applied_to_sampling_or_loss"] for e in self.episodes
        ):
            raise ValueError("Selection/weighting changed")
        self.ends = np.cumsum([e["frames"] for e in self.episodes])
        self.starts = np.concatenate([[0], self.ends[:-1]])
        self.index = SimpleNamespace(num_windows=int(self.ends[-1]), fingerprint=self.identity)
        if self.index.num_windows != 407143:
            raise ValueError("Window count changed")
        stats = json.loads(stats_blob)
        if stats["dataset_version"] != spec["dataset_version"] or stats["validation_fraction"] != 0:
            raise ValueError("Wrong recipe")
        norms = stats["normalization"]["stats"]
        self.action_norm = Normalizer(norms["action"]["mean"], norms["action"]["std"])
        self.state_norm = Normalizer(norms["state"]["mean"], norms["state"]["std"])
        if self.action_norm.dim != 8 or self.state_norm.dim != 8:
            raise ValueError("Native8 norms required")
        tp = text_dir.removeprefix("gs://").rstrip("/")
        checks = json.loads(self.fs.cat_file(tp + "/checksums.json"))
        emb = self.fs.cat_file(tp + "/emb.f16")
        mask = self.fs.cat_file(tp + "/mask.u8")
        if (
            hashlib.sha256(emb).hexdigest() != checks["emb.f16"]
            or hashlib.sha256(mask).hexdigest() != checks["mask.u8"]
        ):
            raise ValueError("Text SHA mismatch")
        self.text = np.frombuffer(emb, dtype="<f2").reshape(4, 128, 4096)
        mask = np.frombuffer(mask, dtype="u1").reshape(4, 128).astype(bool)
        self.task_ids = json.loads(self.fs.cat_file(tp + "/task_to_row.json"))
        tasks = json.loads(self.fs.cat_file(self.prefix + "/tasks.json"))
        text_meta = json.loads(self.fs.cat_file(tp + "/meta.json"))
        texts = json.loads(self.fs.cat_file(tp + "/texts.json"))
        if (
            not np.isfinite(self.text).all()
            or np.any(self.text[~mask] != 0)
            or sorted(self.task_ids.values()) != list(range(4))
            or any(
                texts[self.task_ids[t["id"]]] != text_meta["template"].format(task=t["instruction"])
                for t in tasks
            )
        ):
            raise ValueError("Invalid text task/padding")
        self.host_id, self.n_hosts = int(host_id), int(n_hosts)
        if not 0 <= self.host_id < self.n_hosts <= 407143:
            raise ValueError("Invalid host count")
        self.lo = 407143 * self.host_id // self.n_hosts
        self.hi = 407143 * (self.host_id + 1) // self.n_hosts
        self.owned = np.flatnonzero((self.ends > self.lo) & (self.starts < self.hi))
        self.arrays = {}
        self.pool = None
        self._step = 0
        self.cache = (
            Path(os.environ.get("FASTWAM_FRANKA_CACHE", "/tmp/directact-franka-cache")) / self.identity
        )
        self.cache.mkdir(parents=True, exist_ok=True)

    def data_spec(self):
        return dict(
            benchmark="franka",
            manifest_sha256=self.identity,
            episodes=1000,
            windows=407143,
            fps=30,
            action_dim=8,
            state_dim=8,
            action_horizon=32,
            execution_horizon=8,
            action_shift=0,
            normalization="separate alltrain state/action zscore; FP32; clip+-5",
            quality_weighting=False,
            validation=False,
            sampling="equal global-window strata per host, replacement within stratum; native host/step RNG",
            alignment="measured state[t], causal paired robot_action[t:t+32], repeats retained",
            image="decode JPEGq95 RGB; float32 AA224; main/wrist horizontal224x448",
            padding="replicate last row; valid masks",
        )

    def _asset(self, index):
        row = self.episodes[int(index)]
        if self.local:
            return Episode(Path(self.prefix) / row["path"], row)
        target = self.cache / Path(row["path"]).name
        if not target.exists():
            tmp = target.with_suffix(".partial")
            self.fs.get_file(self.prefix + "/" + row["path"], str(tmp))
            with tmp.open("rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest()
            if tmp.stat().st_size != row["bytes"] or digest != row["sha256"]:
                tmp.unlink(missing_ok=True)
                raise ValueError("Downloaded TWP4 hash/size mismatch")
            tmp.replace(target)
        else:
            with target.open("rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest()
            if target.stat().st_size != row["bytes"] or digest != row["sha256"]:
                raise ValueError("Cached TWP4 hash/size mismatch")
        return Episode(target, row)

    def start(self):
        with concurrent.futures.ThreadPoolExecutor(8) as pool:
            for i, e in zip(self.owned, pool.map(self._asset, self.owned)):
                self.arrays[int(i)] = e
        self.pool = concurrent.futures.ThreadPoolExecutor(8)
        print(
            f"[franka] host{self.host_id}/{self.n_hosts}: {len(self.owned)} cached episodes, starts[{self.lo},{self.hi})",
            flush=True,
        )
        return self

    def seek(self, step):
        self._step = int(step)
        return self

    def _window(self, pair):
        eid, start = map(int, pair)
        row = self.episodes[eid]
        ep = self.arrays[eid]
        ai, ap, vi, vp = window_indices(start, row["frames"])
        frames = {int(i): canvas_frame(ep.image(i, 0), ep.image(i, 1)) for i in np.unique(vi)}
        pixels = np.stack([frames[int(i)] for i in vi]).transpose(3, 0, 1, 2)
        raw = ep.action[ai].copy()
        si = np.minimum(start + np.arange(33), row["frames"] - 1)
        return dict(
            video=pixels,
            raw_action=raw,
            action=self.action_norm.forward(raw),
            proprio=self.state_norm.forward(ep.state[si]),
            context=self.text[self.task_ids[row["task"]]],
            context_mask=np.ones(128, bool),
            image_is_pad=vp,
            action_is_pad=ap,
        )

    def sample_batch(self, rng, batch_size, **kwargs):
        draws = rng.integers(self.lo, self.hi, size=batch_size)
        eid = np.searchsorted(self.ends, draws, side="right")
        starts = draws - self.starts[eid]
        rows = list(self.pool.map(self._window, zip(eid, starts)))
        out = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
        self._step += 1
        out.update(
            episode_id=eid,
            window_start=starts,
            instructions=[self.episodes[int(i)]["instruction"] for i in eid],
        )
        return out

    def close(self):
        if self.pool is not None:
            self.pool.shutdown(wait=True)
        for e in self.arrays.values():
            e.close()
        self.arrays.clear()
