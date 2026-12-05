# Native tracker evaluation: source-planar-v1

Baseline trackers receive the original RGB image and use their upstream cropping,
padding, resizing and state updates. The shared adapter does not apply panoramic
search sampling. GASA and PUTrack use their separate search-branch adapters.

For visual initialization, visible GT segments are enclosed by one planar box.
A target spanning both image edges therefore has an initialization box spanning
the image width. Language-only trackers receive the target description without a
GT box. Later frames receive no GT information and are not reinitialized.

Predicted boxes are intersected with the image rectangle. Invalid boxes and empty
masks are missing predictions. Segmentation trackers return the planar bounding
box of the selected instance's complete mask. Baseline outputs are not wrapped
across image edges. Tracker memory and template updates follow upstream defaults;
each target starts with independent state.

Metrics use the panoramic annotation geometry: circular IoU, periodic horizontal
normalized center distance and angular precision. Initialization and invisible
frames are excluded from tracking scores. The metric protocol is specified in
[metric_protocol.tex](../results/experimental_details/metric_protocol.tex).

Run an archived baseline configuration through the portable entry point:

```bash
python release/reproduce.py infer zero_shot/MCITrack --gpus 0 --output /tmp/panouav-mcitrack
```

For a new native baseline run, `scripts/run_native_source_eval.sh` accepts
`MODEL`, `MODE`, `DATA_ROOT`, `SPLIT`, `CHECKPOINT`, `PYTHON_BIN`, `GPU_IDS` and
`OUT_ROOT`. DTPTrack requires a complete tracker checkpoint; its backbone weights
alone do not define a zero-shot tracker. Model interfaces are documented in
[MODEL_EVALUATION_INTERFACES.md](MODEL_EVALUATION_INTERFACES.md).
