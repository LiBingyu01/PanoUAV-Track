# Data and input protocol

The benchmark uses RGB video. The `vision`, `language` and `vl` settings specify
how the target is identified; every setting still receives video images.

Data are organized as
`data/final_V2/{train,val,test}/{light,night,simulation}/{sequences,annotations}/`,
with sequence lists in `data/final_V2/split/`. Multiple annotated targets share
the same video frames and are evaluated as independent single-object tasks.
`pano_track.benchmark.iter_final_tasks` reads the images, object identities,
visibility, descriptions and segmented seam annotations.

Coordinates are zero-based pixel `xywh`. ERP ground truth can contain visible
segments at both horizontal image edges. The evaluator preserves this geometry;
the baseline model interface uses the planar initialization convention documented
in [NATIVE_SOURCE_EVALUATION.md](NATIVE_SOURCE_EVALUATION.md).

| Mode | Target prompt | Subsequent input |
|---|---|---|
| `vision` | Initial image and GT box | Images and tracker state |
| `language` | Initial image and target description, without GT box | Images, description and tracker state |
| `vl` | Initial image, GT box and model-supported language/category prompt | Images, prompt and tracker state |

No mode receives subsequent GT boxes. Tracking metrics exclude initialization
and invisible frames, and aggregate targets with equal weight. See the
[metric specification](../results/experimental_details/metric_protocol.tex) for
IoU thresholds, numerical integration, PNorm and PAng.

The perspective data are in `data/final_V2/test_Perspective_final_use/`.
Perspective evaluation uses planar IoU. The paired experiment's task mapping and
valid-frame lists are retained in
`results/Perspective-to-Spherical_Generalization/task_mapping.json`.
