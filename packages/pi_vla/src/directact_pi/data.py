"""Read shared author episodes; own OpenPI transforms/stats and replayable sampler."""

import concurrent.futures as cf, hashlib, io, json, os, threading
from pathlib import Path
from functools import lru_cache
import numpy as np
from openpi import transforms
from openpi.models import model as mb, tokenizer as tokmod
from openpi.policies import libero_policy
from openpi.shared import normalize
from openpi_client import image_tools


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(data):
    return sha(json.dumps(data, sort_keys=True).encode())


class Source:
    def __init__(self, prefix, cache):
        self.prefix = prefix.rstrip("/")
        self.cache = Path(cache)
        self.cache.mkdir(parents=True, exist_ok=True)
        if prefix.startswith("gs://"):
            import gcsfs

            self.fs = gcsfs.GCSFileSystem()
        else:
            self.fs = None

    def read(self, path):
        return (
            self.fs.cat_file((self.prefix + "/" + path).removeprefix("gs://"))
            if self.fs
            else (Path(self.prefix) / path).read_bytes()
        )

    def file(self, desc):
        target = self.cache / "raw" / desc["sha256"]
        target.parent.mkdir(exist_ok=True)
        if not target.exists():
            b = self.read(desc["path"])
            assert sha(b) == desc["sha256"], desc["path"]
            temp = target.with_suffix(".tmp-" + str(threading.get_ident()))
            temp.write_bytes(b)
            temp.replace(target)
        return target


class Corpus:
    def __init__(self, prefixes, cache, cache_format="npy"):
        assert cache_format in ("npy", "npz")
        self.cache_format = cache_format
        self.rows = []
        self.manifests = []
        self.sources = []
        self.ends = []
        total = 0
        for i, prefix in enumerate(prefixes):
            src = Source(prefix, Path(cache) / str(i))
            doc = json.loads(src.read("manifest.json"))
            assert doc["format"] == "libero-episodes-v1" and doc["source_repo"] == "yuanty/LIBERO-fastwam"
            assert doc["source_revision"] == "ee018b997c430bb12b5bf3c892d744798c5a2f91"
            self.sources.append(src)
            self.manifests.append(doc)
            for row in doc["episodes"]:
                assert row["length"] > 0 and len(row["videos"]) == 2
                self.rows.append((i, row))
                total += row["length"]
                self.ends.append(total)
            assert sum(e["length"] for e in doc["episodes"]) == doc["num_frames"]
        assert len({m["suite"] for m in self.manifests}) == len(self.manifests)
        self.N = total
        self.ends = np.asarray(self.ends)
        self.starts = np.r_[0, self.ends[:-1]]
        self.digest = canonical(self.manifests)
        self.lock = threading.Lock()
        self.locks = {}

    def arrays(self, index):
        source, row = self.rows[index]
        src = self.sources[source]
        with np.load(src.file(row["arrays"])) as z:
            state = np.array(z["state"])
            action = np.array(z["action"])
        assert state.shape == (row["length"], 8) and action.shape == (row["length"], 7)
        assert (
            np.isfinite(state).all()
            and np.isfinite(action).all()
            and action[:, 6].min() >= 0
            and action[:, 6].max() <= 1
        )
        action[:, 6] = (
            1.0 - 2.0 * action[:, 6]
        )  # Convert author open fraction to simulator/native OpenPI polarity once.
        return state.astype(np.float32), action.astype(np.float32)

    @lru_cache(maxsize=16)
    def small_arrays(self, index):
        return self.arrays(index)

    def locate(self, global_index):
        ep = int(np.searchsorted(self.ends, global_index, side="right"))
        return ep, int(global_index - self.starts[ep])

    def clip_chunk(self, ep, frame, horizon=10):
        state, action = self.small_arrays(ep)
        return state[frame], action[np.minimum(frame + np.arange(horizon), len(action) - 1)]

    def video(self, ep, camera):
        import av

        source, row = self.rows[ep]
        src = self.sources[source]
        desc = row["videos"][camera]
        path = src.cache / (
            "rgb224-v1-" + desc["sha256"] + (".npz" if self.cache_format == "npz" else ".npy")
        )
        with self.lock:
            lock = self.locks.setdefault(str(path), threading.Lock())
        with lock:
            if not path.exists():
                frames = []
                with av.open(str(src.file(desc))) as container:
                    container.streams.video[0].thread_type = "AUTO"
                    container.streams.video[0].codec_context.thread_count = 2
                    for frame in container.decode(video=0):
                        frames.append(image_tools.resize_with_pad(frame.to_ndarray(format="rgb24"), 224, 224))
                assert len(frames) == row["length"], (desc["path"], len(frames), row["length"])
                temp = path.with_suffix(".tmp-" + str(threading.get_ident()))
                with open(temp, "wb") as f:
                    if self.cache_format == "npz":
                        np.savez_compressed(f, frames=np.stack(frames))
                    else:
                        np.save(f, np.stack(frames))
                temp.replace(path)
        return path

    def frame(self, ep, camera, t):
        path = self.video(ep, camera)
        if self.cache_format == "npz":
            with np.load(path) as z:
                return np.array(z["frames"][t])
        return np.array(np.load(path, mmap_mode="r")[t])


class Dataset:
    def __init__(
        self,
        prefixes,
        stats_path,
        tokenizer,
        *,
        cache,
        host_id=0,
        n_hosts=1,
        batch_size=256,
        seed=42,
        start_step=0,
        horizon=10,
        cache_format="npy",
    ):
        self.corpus = Corpus(prefixes, cache, cache_format=cache_format)
        self.stats = normalize.deserialize_json(Path(stats_path).read_text())
        self.seed = seed
        self.horizon = int(horizon)
        assert self.horizon > 0
        self.host_id = host_id
        self.n_hosts = n_hosts
        self.batch_size = batch_size
        self.next_step = start_step
        assert batch_size % n_hosts == 0 and self.corpus.N >= batch_size
        self.epoch_updates = self.corpus.N // batch_size
        self.pool = cf.ThreadPoolExecutor(8)
        self.transform = transforms.compose(
            [
                libero_policy.LiberoInputs(mb.ModelType.PI05),
                transforms.Normalize(self.stats, use_quantiles=True),
                transforms.ResizeImages(224, 224),
                transforms.TokenizePrompt(tokenizer, discrete_state_input=False),
            ]
        )

    def start(self):
        return self

    def close(self):
        self.pool.shutdown(wait=True)

    @lru_cache(maxsize=2)
    def permutation(self, epoch):
        return np.random.default_rng(np.random.SeedSequence([self.seed, epoch])).permutation(self.corpus.N)

    def indices(self, step):
        epoch, batch = divmod(step, self.epoch_updates)
        n = self.batch_size // self.n_hosts
        start = batch * self.batch_size + self.host_id * n
        return self.permutation(epoch)[start : start + n]

    def sample(self, index):
        ep, t = self.corpus.locate(index)
        src, row = self.corpus.rows[ep]
        state, actions = self.corpus.clip_chunk(ep, t, self.horizon)
        images = [self.corpus.frame(ep, i, t) for i in range(2)]
        data = self.transform(
            {
                "observation/image": images[0],
                "observation/wrist_image": images[1],
                "observation/state": state.copy(),
                "actions": actions.copy(),
                "prompt": row["task"],
            }
        )
        assert data["actions"].shape == (self.horizon, 7) and data["state"].shape == (8,)
        return data, ep, t

    def batch(self, step, local_batch=None):
        assert step == self.next_step, (step, self.next_step)
        if local_batch is not None:
            assert local_batch == self.batch_size // self.n_hosts
        samples = list(self.pool.map(self.sample, self.indices(step)))
        self.next_step += 1
        import jax

        data = jax.tree.map(lambda *x: np.stack(x), *[s[0] for s in samples])
        data["episode_id"] = np.array([s[1] for s in samples])
        data["window_start"] = np.array([s[2] for s in samples])
        return data

    def state(self):
        return {
            "sampler": "numpy-PCG64-permutation-epoch-drop_last-v1",
            "seed": self.seed,
            "frames_windows": self.corpus.N,
            "epoch_updates": self.epoch_updates,
            "effective_batch": self.batch_size,
            "hosts": self.n_hosts,
            "manifest_sha256": self.corpus.digest,
            "stats_sha256": canonical(
                {
                    k: {f: np.asarray(getattr(v, f)).tolist() for f in ["mean", "std", "q01", "q99"]}
                    for k, v in self.stats.items()
                }
            ),
        }
