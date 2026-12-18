"""List, inspect, bind or fully verify a model checkpoint without JAX."""

import _bootstrap
import argparse
import hashlib
import json
from pathlib import Path
from directact_common.registry import ROOT, records, get, checkpoint

p = argparse.ArgumentParser()
p.add_argument("command", choices=["list", "inspect", "bind", "verify"])
p.add_argument("identity", nargs="?")
p.add_argument("--path")
p.add_argument("--full", action="store_true")
a = p.parse_args()
if a.command == "list":
    for r in records():
        path = ROOT / r["local_checkpoint"]
        state = "local" if path.is_dir() else "unbound"
        print(
            f"{r['id']:46s} {r['training_step']:6d} H{r['prediction_horizon']:<2d} {r['bytes'] / 2**30:6.2f} GiB {state}"
        )
else:
    r = get(a.identity)
    if a.command == "inspect":
        path = Path(a.path) if a.path else ROOT / r["local_checkpoint"]
        print(json.dumps({**r, "bound_locally": path.is_dir()}, indent=2))
    elif a.command == "bind":
        path = Path(a.path).expanduser().resolve(strict=True)
        if not path.is_dir():
            raise NotADirectoryError(path)
        dest = ROOT / r["local_checkpoint"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.is_symlink():
            dest.unlink()
        elif dest.exists():
            raise FileExistsError("Refusing to replace a real directory: " + str(dest))
        dest.symlink_to(path, target_is_directory=True)
        print(dest)
    else:
        path = checkpoint(r, a.path)
        files = sorted(p for p in path.rglob("*") if p.is_file())
        result = dict(id=a.identity, files=len(files), bytes=sum(p.stat().st_size for p in files))
        if result["bytes"] != r["bytes"]:
            raise RuntimeError("Checkpoint byte inventory differs")
        if a.full:
            h = hashlib.sha256()
            for f in files:
                h.update(str(f.relative_to(path)).encode() + b"\0")
                with f.open("rb") as stream:
                    for b in iter(lambda: stream.read(8 * 1024**2), b""):
                        h.update(b)
            result["tree_sha256"] = h.hexdigest()
            manifest = json.loads((ROOT / "configs/public_checkpoints.json").read_text())
            bound = [x for x in manifest["checkpoints"] if x.get("default_recipe_id") == r["id"]]
            if bound:
                if len(bound) != 1 or bound[0]["tree_sha256"] != result["tree_sha256"]:
                    raise RuntimeError("Parameter content differs from the published default")
                result["matches_public_default"] = True
        result["verification"] = "all content hashed" if a.full else "file inventory only; not tensor parity"
        print(json.dumps(result, indent=2))
