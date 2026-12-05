# PanoUAV-Track

## Full-Spherical UAV Visual Tracking in the Wild

I introduce **PanoUAV-Track**, a benchmark for single-object tracking in
full-spherical UAV videos. I release the benchmark interfaces, the evaluation
protocol, the baseline integrations, the training entry points, and **PUTrack**
in this repository.

The benchmark contains 1,895 sequences, 507,961 frames, and 2,872 annotated
objects from daylight, nighttime, and simulated flight. Every frame is a
360° × 180° equirectangular (ERP) image. My goal is to make panoramic tracking
experiments easy to inspect and repeat: every run records its data split,
checkpoint, model variant, source revision, and output directory.

| Resource | Link |
|---|---|
| Paper | [arXiv:2611.27383](https://arxiv.org/abs/2611.27383) |
| Project page | [libingyu01.github.io/PanoUAV-Track](https://libingyu01.github.io/PanoUAV-Track/) |
| Dataset | [kkk2026/PanoUAV-Track](https://huggingface.co/datasets/kkk2026/PanoUAV-Track) |
| Checkpoints | [OtherModel_noft](https://huggingface.co/kkk2026/PanoUAV-Track_OtherModel_noft), [PUTrack](https://huggingface.co/kkk2026/PanoUAV-Track_PUTrack), [OtherModel_ft](https://huggingface.co/kkk2026/PanoUAV-Track_OtherModel_ft) |

The dataset is not included in this code release and I do not upload it from
this repository. The three checkpoint repositories are currently private by
request; access requires permission from the Hugging Face account owner.

## What I release

I provide three practical workflows:

1. **Direct inference** with released trackers and PUTrack.
2. **PanoUAV fine-tuning** with the common train → validation checkpoint
   selection → test protocol.
3. **PUTrack**, my geometry-aware OSTrack adaptation for ERP distortion and
   horizontal seam discontinuity.

The `models/` directory keeps each upstream implementation in its own Python
namespace. `pano_track/` contains the shared data and evaluation interfaces.
`tools/` contains the release-level commands, while `weights/manifest.json`
records the exact files published to Hugging Face. Large datasets, checkpoints,
predictions, and logs are intentionally downloaded or generated at runtime;
they are not committed to Git history.

## Installation

I recommend Python 3.9 or newer for the shared tools. Each native tracker keeps
its original PyTorch/CUDA requirements; the environment files and model-specific
instructions remain in the corresponding `models/` directory.

```bash
git clone https://github.com/LiBingyu01/PanoUAV-Track.git
cd PanoUAV-Track
python -m venv .venv
source .venv/bin/activate
python -m pip install -r release/requirements-eval.txt
python -m pip install -r requirements-tools.txt
```

I download the dataset separately and either restore it to `data/final_V2/` or
pass its location with `--data-root`.

The expected local dataset is the `final_V2` release of PanoUAV-Track. In my
workspace it is stored at `/lby_data01/zhaozy/lby/PanoUAV-Track/data/final_V2`;
on another machine, use the path where that directory was restored.

## Checkpoints

The three Hugging Face repositories are separated by experiment regime:

| Repository | Contents |
|---|---|
| `PanoUAV-Track_OtherModel_noft` | Complete released checkpoints used for zero-shot evaluation of the other baselines |
| `PanoUAV-Track_PUTrack` | The released OSTrack checkpoint used by zero-shot PUTrack and the validation-selected PUTrack checkpoint |
| `PanoUAV-Track_OtherModel_ft` | Validation-selected PanoUAV fine-tuned checkpoints for the trainable baselines |

I do not label an experiment “fine-tuned” unless its checkpoint was trained on
the PanoUAV train split and selected on validation. SAM2.1, SAM2Long, and SAM3.1
are inference-only in this release. DTPTrack has no complete official released
zero-shot tracker checkpoint, so I do not fabricate one from a backbone.

Download published files into the local checkpoint tree with:

```bash
python tools/download_release_weights.py --repo PUTrack
python tools/download_release_weights.py --repo OtherModel_noft
python tools/download_release_weights.py --repo OtherModel_ft
# Download backbone and auxiliary initialization files as well:
python tools/download_release_weights.py --initialization
```

## Direct inference

The unified launcher accepts a model name, regime, split, GPU list, and output
directory. I recommend a short smoke run before a complete test evaluation.

```bash
python tools/infer.py --model PUTrack --regime zero_shot \
  --data-root data/final_V2 --split val --gpus 0 --max-tasks 2 \
  --output runs/putrack_smoke

python tools/infer.py --model OSTrack --regime zero_shot \
  --data-root data/final_V2 --split test --gpus 0,1 \
  --output runs/ostrack_zero_shot
```

The launcher preserves the source-planar-v1 protocol: the native tracker sees
the original RGB frame and the initial planar bounding box, and the evaluator
computes circular ERP metrics. A partial run created with `--max-tasks` is a
launch check, not a benchmark result.

## Fine-tuning

I keep the native network, loss, optimizer, and checkpoint format. The common
launcher controls the PanoUAV train/validation/test lifecycle and records the
selected checkpoint.

```bash
python tools/finetune.py --model OSTrack --data-root data/final_V2 \
  --gpus 0,1,2,3 --epochs 100 --output runs/ostrack_ft

# One-epoch environment check:
python tools/finetune.py --model OSTrack --data-root data/final_V2 \
  --gpus 0 --smoke --output runs/ostrack_smoke
```

The supported trainable models are DTPTrack, DUTrack, JointNLT, MVLM, ORTrack,
OSTrack, SGLATrack, UETrack, and UVLTrack. Foundation models are inference-only.
For model-specific CUDA extensions, I follow the upstream environment rather
than silently replacing it with a generic environment.

## PUTrack

PUTrack keeps the OSTrack network and changes only the search branch:

- **LAPS** expands the horizontal search extent according to the latitude of
  the previous prediction.
- **SASC** samples a continuous crop across the ERP seam with periodic bilinear
  sampling and maps the prediction back to ERP `xywh` coordinates.

The implementation and configuration files are in
`models/01_visual/PUTrack/`. The full launcher is also available directly:

```bash
cd models/01_visual/PUTrack
./run_putrack.sh --config configs/default.json --split test --gpus 0,1 \
  --checkpoint ../../../checkpoints_pretrained/PUTrack/zero_shot/OSTrack_ep0300.pth.tar \
  --data-root ../../../data/final_V2 --output ../../../runs/putrack_test
```

I keep the original `OSTrack_GASA` name in the source tree for provenance and
the renamed `PUTrack` tree for the paper-facing interface. The geometry unit
tests can be run without a GPU:

```bash
PYTHONPATH=models/01_visual/PUTrack python -m unittest discover \
  -s models/01_visual/PUTrack/tests -v
```

## Evaluation and citation

I compute AUC, PNorm, PAng, AUCC, AUCS, and FPS with the shared code in
`pano_track/` and the protocol files under `configs/`. Saved prediction files
can be scored again without loading a model. Please cite:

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

## License and acknowledgements

I release the original PanoUAV-Track glue code under the MIT License. The
upstream trackers and their checkpoints remain under their own licenses; I keep
their notices in each model directory and list the source commits in
`manifests/download.lock.json`. Please read those notices before redistribution.
