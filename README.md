# PanoUAV-Track

## Full-Spherical UAV Visual Tracking in the Wild

<p align="center">
  <a href="https://arxiv.org/abs/2611.27383"><img src="https://img.shields.io/badge/Paper-arXiv-b31b1b.svg" alt="Paper"></a>
  <a href="https://huggingface.co/datasets/kkk2026/PanoUAV-Track"><img src="https://img.shields.io/badge/Dataset-Hugging%20Face-ffd21e.svg" alt="Dataset"></a>
  <a href="https://github.com/LiBingyu01/PanoUAV-Track"><img src="https://img.shields.io/github/stars/LiBingyu01/PanoUAV-Track?style=social" alt="GitHub stars"></a>
</p>

<p align="center"><a href="README_zh.md">中文 README</a> · <a href="https://libingyu01.github.io/PanoUAV-Track/">Project Page</a> · <a href="https://arxiv.org/abs/2611.27383">Paper</a></p>

PanoUAV-Track is a benchmark and codebase for **single-object tracking from
UAV-mounted omnidirectional cameras**. Each frame covers a full
`360° × 180°` field of view and is represented as an equirectangular (ERP)
image. The release includes the benchmark interfaces, geometry-aware
evaluation protocol, baseline integrations, training and inference launchers,
and **PanoUAV-Tracker (PUTrack)**.

<p align="center">
  <img src="assets/overview.png" alt="Perspective, ground-level panoramic, and full-spherical UAV tracking" width="100%">
</p>

The benchmark exposes the gap between perspective tracking and spherical UAV
tracking. Targets change scale with latitude, move continuously across the
ERP seam, and can appear at arbitrary azimuths and elevations. The benchmark
and PUTrack are designed to make these effects measurable and reproducible.

## 📢 Updates

- **2026-11-20:** PanoUAV-Track paper released on arXiv.
- **2026-12-05:** Public code release with unified data, evaluation, model
  adapters, and PUTrack launchers.

## 🌟 Highlights

- **A full-spherical UAV benchmark:** 1,895 sequences, 507,961 frames, and
  2,872 annotated targets from real daytime, real nighttime, and simulated
  flight.
- **Two target-specification protocols:** visual initialization and natural
  language referring expressions, with a shared ground-truth definition.
- **Geometry-aware evaluation:** circular ERP IoU, Success AUC, normalized
  precision, angular precision, and seam robustness.
- **PUTrack:** an OSTrack-compatible tracker with a Geometry-Aware Search
  Adapter (GASA), combining latitude-adaptive search and seam-aware periodic
  sampling.
- **Reproducible experiments:** every run records the split, protocol,
  checkpoint, source revision, and output directory.

## 🛰️ PanoUAV-Track Benchmark

The data pipeline combines real-world 8K panoramic UAV recordings with
simulation. Tracking clips are constructed through target selection,
automatic propagation, frame-level correction, and referring-expression
annotation.

<p align="center">
  <img src="assets/dataset-construction.png" alt="PanoUAV-Track data construction pipeline" width="100%">
</p>

| Property | Value |
|---|---:|
| Observation | `360° × 180°` equirectangular projection |
| Sequences | 1,895 |
| Frames | 507,961 |
| Annotated targets | 2,872 |
| Real daytime sequences | 951 |
| Real nighttime sequences | 606 |
| Simulated sequences | 338 |
| Target specification | Visual, language, and joint visual-language |

The ERP representation is horizontally periodic. A target that is continuous
on the sphere can be split across the left and right image boundaries, so
ordinary planar IoU can score a correct prediction as incorrect. The shared
evaluator therefore uses circular geometry and reports both image-space and
spherical metrics.

<p align="center">
  <img src="assets/difficulty.png" alt="Projection distortion, position jump, and ERP seam split" width="100%">
</p>

## 🚀 PanoUAV-Tracker (PUTrack)

PUTrack keeps the OSTrack network, loss, and checkpoint format. The geometry
changes are isolated in the search branch through GASA:

1. **Latitude-Adaptive Patch Sampling (LAPS)** expands horizontal search
   coverage as the target approaches the poles, where ERP distortion grows.
2. **Seam-Aware Search Cropping (SASC)** uses periodic bilinear sampling to
   construct one continuous search crop when the target crosses the ERP seam.
3. **Geometry-consistent recovery** maps the network prediction back to ERP
   coordinates without changing the native tracker interface.

<p align="center">
  <img src="assets/method.png" alt="PUTrack and GASA overview" width="100%">
</p>

The paper reports the following headline results on the official test split:

| Setting | Tracker | AUC (%) | Seam AUC<sub>C</sub> (%) | Seam AUC<sub>S</sub> (%) | FPS |
|---|---|---:|---:|---:|---:|
| Zero-shot | OSTrack | 75.00 | 63.81 | 57.92 | 143.74 |
| Zero-shot | **PUTrack** | **84.75** | **86.52** | **85.92** | 112.73 |
| In-domain | OSTrack | 77.15 | — | 56.34 | — |
| In-domain | **PUTrack** | **86.57** | — | — | 112.73 |

Zero-shot PUTrack improves AUC by **9.75 points** over the same OSTrack
checkpoint and substantially reduces the performance drop at ERP boundaries.
See the paper for the complete model comparison, ablations, and
perspective-to-spherical analysis.

## 📦 Resources

| Resource | Link |
|---|---|
| Paper | [arXiv:2611.27383](https://arxiv.org/abs/2611.27383) |
| Project page | [libingyu01.github.io/PanoUAV-Track](https://libingyu01.github.io/PanoUAV-Track/) |
| Dataset | [Hugging Face dataset](https://huggingface.co/datasets/kkk2026/PanoUAV-Track) |
| PUTrack checkpoints | [PanoUAV-Track_PUTrack](https://huggingface.co/kkk2026/PanoUAV-Track_PUTrack) |
| Other zero-shot checkpoints | [PanoUAV-Track_OtherModel_noft](https://huggingface.co/kkk2026/PanoUAV-Track_OtherModel_noft) |
| Fine-tuned checkpoints | [PanoUAV-Track_OtherModel_ft](https://huggingface.co/kkk2026/PanoUAV-Track_OtherModel_ft) |

The dataset and checkpoints are downloaded separately and are intentionally
not committed to this repository. Checkpoint repositories may require access
permission from the Hugging Face account owner.

## 🛠️ Installation

The shared tools require Python 3.9 or newer. Native trackers keep their own
PyTorch/CUDA requirements and environment instructions under `models/`.

```bash
git clone https://github.com/LiBingyu01/PanoUAV-Track.git
cd PanoUAV-Track
python -m venv .venv
source .venv/bin/activate
python -m pip install -r release/requirements-eval.txt
python -m pip install -r requirements-tools.txt
```

Restore the `final_V2` dataset under `data/final_V2/`, or provide another
location with `--data-root`.

## ⬇️ Checkpoints

Download the published files into the local checkpoint tree:

```bash
python tools/download_release_weights.py --repo PUTrack
python tools/download_release_weights.py --repo OtherModel_noft
python tools/download_release_weights.py --repo OtherModel_ft

# Backbone and auxiliary initialization files, when required:
python tools/download_release_weights.py --initialization
```

The release does not label an experiment as fine-tuned unless its checkpoint
was trained on the PanoUAV training split and selected on validation. SAM2.1,
SAM2Long, and SAM3.1 are inference-only in this release.

## ▶️ Direct Inference

The unified launcher accepts a model, regime, split, GPU list, and output
directory. A short smoke run checks the environment before a complete test:

```bash
python tools/infer.py --model PUTrack --regime zero_shot \
  --data-root data/final_V2 --split val --gpus 0 --max-tasks 2 \
  --output runs/putrack_smoke

python tools/infer.py --model OSTrack --regime zero_shot \
  --data-root data/final_V2 --split test --gpus 0,1 \
  --output runs/ostrack_zero_shot
```

`--max-tasks` creates a launch check, not a benchmark result. The native
tracker receives the original RGB frame and the protocol-defined initial
prompt; the shared evaluator computes circular ERP metrics.

## 🔧 Fine-tuning

The common launcher controls the train → validation checkpoint selection →
test lifecycle while preserving each native network, loss, optimizer, and
checkpoint format.

```bash
python tools/finetune.py --model OSTrack --data-root data/final_V2 \
  --gpus 0,1,2,3 --epochs 100 --output runs/ostrack_ft

# One-epoch environment check:
python tools/finetune.py --model OSTrack --data-root data/final_V2 \
  --gpus 0 --smoke --output runs/ostrack_smoke
```

Trainable integrations include DTPTrack, DUTrack, JointNLT, MVLM, ORTrack,
OSTrack, SGLATrack, UETrack, and UVLTrack. Foundation models are inference
only. Model-specific CUDA extensions should follow the upstream environment.

## 📏 Evaluation Protocol

The shared implementation in `pano_track/` and `configs/` provides:

- `AUC`: Success AUC over circular ERP IoU;
- `PNorm`: normalized center precision;
- `PAng`: spherical angular precision;
- `AUC_C` and `AUC_S`: full-trajectory and seam-frame robustness;
- `FPS`: tracker throughput with frame I/O excluded according to the protocol.

Saved predictions can be rescored without loading a tracker. Protocol details,
split definitions, and input restrictions are documented in
[`docs/DATA_PROTOCOL.md`](docs/DATA_PROTOCOL.md) and
[`configs/protocols.json`](configs/protocols.json).

## 🗂️ Repository Structure

```text
PanoUAV-Track/
├── configs/                 # Frozen protocols, model interfaces, and jobs
├── data/                    # Dataset placeholder and local manifests
├── docs/                    # Benchmark, training, and model documentation
├── models/                  # Isolated upstream tracker namespaces
├── pano_track/              # Shared data, geometry, adapters, and metrics
├── scripts/                 # Preparation, evaluation, and training helpers
├── tests/                   # Protocol and geometry unit tests
├── tools/                   # Release-level inference and fine-tuning launchers
├── weights/                 # Published checkpoint manifest
└── assets/                  # Paper figures used in this README
```

## 📚 Citation

```bibtex
@article{li2026panouavtrack,
  title         = {{PanoUAV-Track}: Full-Spherical {UAV} Visual Tracking in the Wild},
  author        = {Li, Bingyu and Yang, Lichang and Zhao, Zhiyuan and Gao, Junyu and Li, Xuelong},
  journal       = {arXiv preprint arXiv:2611.27383},
  year          = {2026},
  eprint        = {2611.27383},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV}
}
```

## 📄 License and Acknowledgements

The PanoUAV-Track glue code is released under the MIT License. Upstream
trackers, dependencies, and checkpoints retain their original licenses; the
corresponding notices are kept in each model directory and summarized in
`THIRD_PARTY_NOTICES.md` and `manifests/download.lock.json`.

The figures in `assets/` are reproduced from the PanoUAV-Track paper under the
paper's CC BY 4.0 license. The benchmark and adapters build on the open-source
tracking, segmentation, and foundation-model communities.
