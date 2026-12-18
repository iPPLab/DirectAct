# Source and asset notices

New DirectAct contributions are licensed under the [MIT License](LICENSE). Third-party code retains its own notices and license conditions.

| Component | Source | License / notice |
| --- | --- | --- |
| Fast-WAM architecture and reference behavior | [FastWAM](https://github.com/yuantianyuan01/FastWAM) | [MIT](LICENSES/FastWAM-MIT.txt) |
| JAX Wan, attention, MoT, data and training infrastructure | [FastWAM-JAX](https://github.com/iPPLab/FastWAM-JAX/tree/54e1ad264eedae85472edda3ddd159557fc46a00) | [MIT](LICENSES/FastWAM-JAX-MIT.txt), with inherited upstream notices |
| MaxDiffusion / Wan components | Attribution retained in source | [Apache-2.0](LICENSES/Apache-2.0.txt) |
| OpenPI and OpenPI-client source subset | [OpenPI](https://github.com/Physical-Intelligence/openpi) | [Apache-2.0](third_party/openpi/LICENSE) |
| Big Vision / Gemma code | Headers retained in OpenPI source | Apache-2.0; [Gemma asset terms](third_party/openpi/LICENSE_GEMMA.txt) |
| RoboTwin client behavior | [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin), through FastWAM-JAX | [MIT](LICENSES/RoboTwin-MIT.txt) |

[Source provenance](LICENSES/source_provenance.json) pins the public FastWAM-JAX revision and hashes checked against the earlier ports. The code is not byte-identical: DirectAct adds method-specific losses, interval conditioning, recovery options and benchmark adapters. Older TinyWAM attribution remains where it describes the source lineage; the corresponding implementations can now be inspected in the pinned public FastWAM-JAX source.

Local OpenPI changes include the optional tokenizer path, a portable example data path, and cache permission handling. Cache operations ensure owner access without automatically granting other users write access. The numerical OpenPI model code retains its original headers. The source subset is not an unmodified full OpenPI distribution.

Code licensing does not grant permission to redistribute Wan, PaliGemma, UMT5, benchmark datasets/assets, model weights or demonstration videos. Follow the upstream terms for each asset. Private Franka demonstrations and robot-controller credentials are not included. Published weights require their own model cards and upstream notices.
