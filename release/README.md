# Release metadata

This directory contains the evaluation requirements and source provenance for
the code release. Large datasets, model checkpoints, archived predictions, and
private experiment logs are intentionally kept outside the repository.

For the supported public entry points, run the commands from the repository
root:

```bash
python tools/download_release_weights.py --repo PUTrack
python tools/infer.py --model PUTrack --regime zero_shot \
  --data-root data/final_V2 --split test --gpus 0 \
  --output runs/putrack_test
python tools/finetune.py --model OSTrack --data-root data/final_V2 \
  --gpus 0 --smoke --output runs/ostrack_smoke
```

The older experiment archive and its generated results are not part of this
code-only release. Use `tools/infer.py` and `tools/finetune.py` for new runs;
model-specific native launchers remain under `scripts/` and `models/`.
