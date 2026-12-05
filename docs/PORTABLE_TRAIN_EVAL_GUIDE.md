# Training and evaluation

Run commands from the repository root in the model's Python environment. See
[environment specifications](../release/environments/README.md) and
[checkpoint requirements](CHECKPOINTS.md).

```bash
python release/reproduce.py list
python release/reproduce.py score zero_shot/OSTrack --output /tmp/panouav-ostrack-score
python release/reproduce.py infer zero_shot/OSTrack --gpus 0 --output /tmp/panouav-ostrack-inference
python release/reproduce.py train trained/OSTrack --gpus 0,1,2,3,4,5,6,7 --output /tmp/panouav-ostrack-training
```

Choose a new output directory for each run. The reproduction entry point resolves
recorded paths against this repository and uses the source version associated
with each experiment. Training settings are in `configs/training_jobs.json`.
The selected trained checkpoints, their selection records, predictions and
metrics are retained under `results/z_train_final/`.

Use `perspective-infer OSTrack --gpus 0 --output <new-directory>` or
`perspective-score --output <new-directory>` with the same reproduction script
for the perspective experiment. Both require `data/final_V2/test_Perspective_final_use/`.

See the [experimental appendix](../results/experimental_details/README.md) for
model-specific initialization, training schedules and checkpoint selection.
