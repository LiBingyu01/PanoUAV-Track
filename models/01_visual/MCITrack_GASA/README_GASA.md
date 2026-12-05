# MCITrack + GASA

This directory keeps the native MCITrack encoder, temporal neck, memory bank, decoder and checkpoint format and adds GASA only to the search branch. LAPS uses latitude-adaptive horizontal expansion with `epsilon=0.20` and `alpha_max=1.25`; SASC uses periodic bilinear sampling at the ERP seam. Template-memory updates remain native planar crops.

Run a complete test split with `run_gasa.sh --config configs/gasa/default.json --checkpoint /absolute/checkpoint --variant mcitrack_b224 --data-root /absolute/data/final_V2 --split test --gpus 0,1,2,3 --output /absolute/output`.

Every target initialization resets temporal tokens, hidden state and memory. Native planar template updates use a canonical horizontal center modulo the panorama width. Turning both modules off is checked against the native tracker on 10 consecutive frames for an interior and a seam-crossing case; reinitialization must reproduce identical predictions. Validation records are under `results/GASA_othermodel/validation`.
