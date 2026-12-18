"""Download one published final model, leaving other methods out of the download."""

import argparse
import hashlib
import json
from pathlib import Path

import _bootstrap  # noqa: F401
from directact_common.registry import ROOT, get


def select_artifact(manifest, recipe, loss=None):
    entries = [
        entry
        for entry in manifest["checkpoints"]
        if entry.get("benchmark", recipe["benchmark"]) == recipe["benchmark"]
        and entry.get("method", recipe["method"]) == recipe["method"]
        and entry["loss"] == (loss or recipe["loss"])
    ]
    if len(entries) != 1:
        raise ValueError("No unique published artifact for the selected method/loss")
    entry = entries[0]
    if entry["status"] not in ("uploaded_content_verified", "published"):
        raise ValueError("This artifact has not been published; see configs/public_checkpoints.json")
    return entry


def verify(folder, inventory):
    expected = {x["path"] for x in inventory["files"]}
    found = {x.relative_to(folder).as_posix() for x in folder.rglob("*") if x.is_file()}
    if expected != found or len(expected) != len(inventory["files"]):
        raise ValueError("Parameter file inventory mismatch")
    for entry in inventory["files"]:
        relative = Path(entry["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Unsafe checkpoint-relative path")
        path = folder / relative
        if not path.is_file() or path.stat().st_size != entry["bytes"]:
            raise ValueError(f"Missing or incomplete checkpoint file: {relative}")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024**2), b""):
                digest.update(block)
        if digest.hexdigest() != entry["sha256"]:
            raise ValueError(f"Checkpoint checksum differs: {relative}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("identity", help="Main configuration ID")
    parser.add_argument("--loss", choices=["huber", "mse"], help="Optional published regression variant")
    parser.add_argument("--output", required=True, help="Local model collection directory")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "configs/public_checkpoints.json").read_text())
    recipe = get(args.identity)
    artifact = select_artifact(manifest, recipe, args.loss)
    revision = manifest.get("download_revision")
    if not revision:
        parser.error("No verified publication revision is available yet")
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        parser.error("Install huggingface_hub in this environment to download weights")
    directory = artifact["hf_directory"]
    norm = artifact.get("normalization_path", "normalization/" + recipe["benchmark"] + ".json")
    root = Path(
        snapshot_download(
            repo_id=manifest["hf_repository"],
            revision=revision,
            allow_patterns=[directory + "/**", norm, "manifest.json", "LICENSE.md", "licenses/**"],
            local_dir=str(Path(args.output).expanduser().resolve()),
        )
    )
    raw = (root / directory / "checksums.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != artifact["inventory_sha256"]:
        raise ValueError("Inventory differs from the pinned release")
    inventory = json.loads(raw)
    if inventory["id"] != artifact["id"] or len(inventory["files"]) != artifact["files"]:
        raise ValueError("Unexpected checkpoint identity or file count")
    parameters = root / directory / "params"
    verify(parameters, inventory)
    print(
        json.dumps(
            dict(
                parameters=str(parameters),
                configuration=str(root / directory / "config.json"),
                normalization=str(root / norm),
                revision=revision,
                content_verified=True,
            ),
            indent=2,
        )
    )
    print("Use --checkpoint with infer.py to select this parameter directory.")


if __name__ == "__main__":
    main()
