# 100-epoch training schedules

All trainable retained trackers use 100 epochs, 60,000 sampled training pairs
per epoch, four-GPU DDP, and a checkpoint interval of 5 epochs. The common
runner ranks checkpoints by aggregate training loss, evaluates only the
best three on the complete `val` split, and evaluates the best val checkpoint
once on `test`.

| Model | Optimizer / base LR / weight decay | Upstream schedule | Effective 100-epoch schedule |
|---|---|---|---|
| DTPTrack | AdamW / `1e-4` / `0.1` | 170 epochs; cosine to `1e-6`; 2-epoch warmup from `1e-7` | cosine horizon 100; warmup 1 |
| OSTrack | AdamW / `4e-4` / `1e-4`; backbone multiplier `0.1` | 300; step 240; CE starts 20, warms 80 | step 80; CE starts 7, warms 27 |
| ORTrack | AdamW / `4e-4` / `1e-4`; backbone multiplier `0.1` | 300; step 240 | step 80; inactive CE defaults also normalized to 7/27 |
| SGLATrack | AdamW / `4e-4` / `1e-4`; backbone multiplier `0.1` | 300; step 240 | step 80; inactive CE defaults also normalized to 7/27 |
| DUTrack | AdamW / `1e-4` / `1e-4`; backbone multiplier `0.1` | 45; step 40; stale inherited CE 20/80 | step 89; CE normalized to 7/27 |
| UETrack | AdamW / `1e-4` / `1e-4`; encoder multiplier `0.1` | 500; step 400 | step 80 |
| UVLTrack | AdamW / `4e-4` / `1e-4`; backbone multiplier `0.1` | 300; cosine; stale warmup 30 and milestones 200/250/290 | cosine horizon 100; dormant fields normalized to warmup 10 and milestones 67/83/97 |

Base learning rates, optimizer types, decay factors, and model-specific loss
weights remain the released model settings. Only epoch-dependent timing is
scaled to the common 100-epoch horizon; this avoids leaving warmup or decay
events beyond the end of training without replacing each paper's optimizer
recipe.

The runtime launcher writes the exact effective values to
`training_schedule.json` below each training run. This changes only runtime
optimization configuration. It does not change network structure, losses, or
checkpoint format.

The three foundation models, SAM 2.1, SAM2Long, and SAM 3.1, are inference-only.
