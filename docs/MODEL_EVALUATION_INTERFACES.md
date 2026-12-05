# Model evaluation interfaces

The current inference contract is [source-planar-v1](NATIVE_SOURCE_EVALUATION.md).
All fifteen registered baseline models use original RGB frames and their upstream
model/search/state code. Initialization uses a single planar annotation envelope;
SAM uses native single-box prompts and an ordinary output mask bounding rectangle.
Prediction coordinates are clipped to the image and never wrapped across the seam.

Use `scripts/run_native_source_eval.sh` for inference. Its default output root is
`results/native_source`. Model weights and an appropriate dependency environment
are still required. DTPTrack requires its full tracker checkpoint explicitly.
The public factories remain in `pano_track/adapters`; DTPTrack uses Trackit.

The common evaluator retains the benchmark circular GT geometry and the existing
AUC/PNorm/PAng definitions. This is not the official evaluator for every source paper.
Historical outputs and archived LAPS/SSIA code are not native-protocol results.
