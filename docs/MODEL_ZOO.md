# Retained model zoo

The following 16 upstream models are registered under `models/`.

| Category | Models |
|---|---|
| Visual-only | DTPTrack, ORTrack, OSTrack, SGLATrack, ODTrack, MCITrack, MambaLCT, LETrack |
| Language-only | JointNLT, MVLM |
| Vision-language | DUTrack, UETrack, UVLTrack |
| Foundation, inference-only | SAM 2.1, SAM2Long, SAM 3.1 |

The pinned source revisions are recorded in `manifests/download.lock.json`.
The machine-readable protocol mapping is `configs/model_interfaces.json`.

Local search adapters are documented separately in [models/README.md](../models/README.md).
They include OSTrack_GASA, PUTrack, DUTrack_GASA, MCITrack_GASA, ODTrack_GASA,
and ORTrack_GASA. The three newest adapters use latitude-adaptive LAPS
(`epsilon=0.20`, `alpha_max=1.25`) and periodic bilinear SASC, without retraining
or modifying native network parameters. See `manifests/gasa_models.json` for
their independent runners and result paths.
