"""Local, hash-checked TWP3 input for the controlled RoboTwin suffix study."""

import csv
import hashlib
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

MANIFESTS = Path(__file__).with_name("manifests")
STATS = "7a02c46cfc8c5e746c0afbe41fca73f723eda34cbc083f8ca54f76d8f7468095"


CONTEXTS = {
    "place_cans_plasticbox": "010ad1023fc4023040834facd812de0b3b5af14df8f87aad1f3d7afac5717613",
    "place_bread_basket": "ad2baf304f5ac4e4e4f19fd9bebead4c63f2c2136cb345582b86bcc237f6774d",
    "stack_blocks_two": "b2140fcffbee1f4088f2942c05b056abbf2717f36e7fd252185db0ead7791c66",
    "blocks_ranking_rgb": "796055403689afdb4c3dd1f84fe7c04f203a2b1c2f113c93c3c5fcdc83f5d700",
    "move_pillbottle_pad": "b5191c42c57ce619826c1eb9b0866e69acf3d16729414172d00ab5538d492310",
}


def rows(name):
    with (MANIFESTS / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


class Sampler:
    def __init__(self, recipe):
        if recipe not in range(1, 6):
            raise ValueError("Select a recipe from 1 to 5")
        self.recipe = recipe
        self.instructions = {x["task"]: x["instruction"] for x in rows("tasks.csv")}
        self.scenes = {}
        for task in sorted(self.instructions):
            groups = defaultdict(list)
            for x in rows("train_pool.csv"):
                if x["task"] == task and x[f"recipe{recipe}"] == "1":
                    groups[x["domain"], x["scene_slot"]].append(x)
            if sum(map(len, groups.values())) != 400:
                raise ValueError(f"Unexpected demo count for {task}")
            self.scenes[task] = [
                sorted(groups[k], key=lambda r: (r["route"], r["replicate"])) for k in sorted(groups)
            ]

    def draw(self, rng, batch_size):
        if batch_size <= 0 or batch_size % 2:
            raise ValueError("Use a positive even host batch")
        tasks = list(self.scenes.values())
        batch = []
        for i in range(batch_size):
            scenes = tasks[rng.integers(len(tasks))]
            routes = scenes[rng.integers(len(scenes))]
            row = routes[rng.integers(len(routes))]
            phase = float(rng.random())
            length = int(row["frames"]) - 1
            # Ordinary windows can also start at zero, by chance.
            start = min(int(phase * length), length - 1) if i < batch_size // 2 else 0
            batch.append((row, start))
        return [batch[i] for i in rng.permutation(batch_size)]


class Dataset(Sampler):
    def __init__(self, root, recipe, **kwargs):
        import numpy as np
        from fastwam_tpu.data.normalize import load_official_stats

        super().__init__(recipe)
        self.root = Path(root)
        self.stats = load_official_stats(
            kwargs["stats_blob"], source=kwargs["stats_source"], expect_sha256=STATS
        )
        self.contexts = {}
        for task in self.scenes:
            path = self.root / "contexts" / (task + ".npy")
            if hashlib.sha256(path.read_bytes()).hexdigest() != CONTEXTS[task]:
                raise ValueError(f"Context checksum differs for {task}")
            self.contexts[task] = np.load(path, allow_pickle=False)
        self.index = SimpleNamespace(num_windows=878002)
        self.episode = lru_cache(maxsize=16)(self._load)

    def _load(self, domain, eid, digest, task, frames):
        import numpy as np
        from fastwam_tpu.data.twp import Episode

        raw = (self.root / domain / "episodes" / (eid + ".twp")).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"Checksum differs for {eid}")
        ep = Episode(raw, expect_id=int(eid))
        if (
            (ep.n_frames, ep.n_cams, ep.action_dim) != (int(frames), 3, 14)
            or ep.seen != [self.instructions[task]]
            or not np.isfinite(ep.actions).all()
        ):
            raise ValueError(f"Invalid episode {eid}")
        return ep

    def window(self, row, start):
        import numpy as np
        from fastwam_tpu.data import canvas, windows

        ep = self.episode(*(row[k] for k in ("domain", "episode_id", "sha256", "task", "frames")))
        vi, vp = windows.video_indices(start, ep.n_frames)
        frames = {}
        for t in np.unique(vi):
            streams = {
                role: canvas.decode_jpeg(ep.jpeg(int(t), j))[None]
                for j, role in enumerate(canvas.CAMERA_ROLES)
            }
            frames[t] = canvas.compose_canvas(streams, source_color_order="rgb")[0]
        ai, ap = windows.action_indices(start, ep.n_frames, action_horizon=32, action_shift=1)
        pi, _ = windows.proprio_indices(start, ep.n_frames, action_horizon=32)
        raw = ep.actions[ai]
        return dict(
            video=np.stack([frames[t] for t in vi]).transpose(3, 0, 1, 2),
            raw_action=raw,
            action=self.stats.action.forward(raw),
            proprio=self.stats.proprio.forward(ep.actions[pi]),
            context=self.contexts[row["task"]],
            context_mask=np.ones(128, bool),
            image_is_pad=vp,
            action_is_pad=ap,
        )

    def sample_batch(self, rng, batch_size, **kwargs):
        import numpy as np

        samples = self.draw(rng, batch_size)
        windows = [self.window(row, start) for row, start in samples]
        return {k: np.stack([w[k] for w in windows]) for k in windows[0]}

    def data_spec(self):
        return dict(
            recipe=self.recipe,
            split="train",
            anchor_fraction=0.5,
            stats_sha256=STATS,
            manifest_sha256=hashlib.sha256((MANIFESTS / "train_pool.csv").read_bytes()).hexdigest(),
        )

    def seek(self, step):
        # The trainer supplies the per-host, per-step RNG explicitly.
        return self

    def start(self):
        return self

    def close(self):
        self.episode.cache_clear()
