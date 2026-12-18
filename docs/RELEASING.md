# Project and paper publication

The project remains usable without a manuscript checkout. The paper describes the research and links to the project; the README explains the implementation and links to the public paper. Model weights live in Hugging Face rather than either source repository.

## Link the public versions

[`project.json`](../project.json) records the project URL and the [arXiv paper](https://arxiv.org/abs/2612.29037). Run `python3 scripts/project_links.py --check` to verify both README files and the BibTeX entry in [CITATION.md](../CITATION.md). To regenerate these after a metadata change, run `python3 scripts/project_links.py` without arguments. Model code does not import publication metadata.

## Prepare a fresh repository

Review and explicitly add intended source files to Git, then run `python3 scripts/release_check.py`. The check reports possible credentials, personal paths, unrecognized cloud buckets, local assets and symlinks without printing matched secret values. It checks tracked working-tree content; separately inspect Git history and binary media metadata.

`python3 scripts/export_code.py --output /path/to/DirectAct-source.tar.gz` exports only Git-tracked files in the public source directories, checks them again, and strips local Unix ownership from archive entries. Untracked temporary files, `.git`, local bindings and weights are excluded. Newly created source files must be reviewed and added to Git before export.

Extract the reviewed archive into the new repository and make the first real release commit. Removing a path in the latest revision does not remove it from old Git commits; keep the internal research history separately. Do not fabricate commit dates. Subsequent fixes use ordinary commits and release tags.

## Publish weights separately

The [publication manifest](../configs/public_checkpoints.json) records the published exports and their pinned revision. Before adding download links, verify each final export, native action dimensions, H/K, normalization assets, loss setting and content checksum against its model card. Record the HF revision after uploading; a training recovery point is not an inference artifact.

## Before calling a release reproducible

Run registry/link checks, numerical method parity, clean installation, a real-device update/save/resume check and benchmark adapter tests. See [release status](RELEASE_STATUS.md) for the present boundary. Preserve the MIT project license and upstream notices; model/data terms remain separate.
