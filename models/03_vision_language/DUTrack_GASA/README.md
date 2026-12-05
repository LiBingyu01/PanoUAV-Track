# DUTrack_GASA

独立的 DUTrack + GASA 推理目录，基于 `../DUTrack` 的网络、语言生成和模板记忆实现，以及 `../../01_visual/OSTrack_GASA` 的搜索几何模块。

- `gasa/laps.py`、`gasa/sasc.py`、`gasa/settings.py`、`gasa/io.py` 从 OSTrack_GASA 复制；默认启用纬度自适应 LAPS（alpha_max=1.5）和 SASC periodic_bilinear。
- `lib/test/tracker/dutrack_gasa.py` 将上述搜索采样与逆映射接入 DUTrack，保留类别条件 BLIP、时间 query 和在线模板记忆。
- 网络权重通过 `strict=True` 完整加载；每个目标重新初始化时间状态。
- 本目录包含独立的 `lib/`、`gasa/`、配置、测试及运行入口；源码来源和 SHA-256 记录在 `source_provenance.json`。
- 上游项目说明保存在 `README_UPSTREAM.md`，算法细节见 `README_GASA.md`。

## 复用已训练权重进行 test 推理

默认解释器为项目根目录 `.venvs/dutrack_gasa/bin/python`。
从当前目录执行：

```bash
bash run_trained_gasa.sh
```

该入口读取 `results/z_train_final/trained/DUTrack/source_planar_encoder_init_100ep/five_metrics/summary.json` 中原测试实际使用的 checkpoint，并核对文件大小和修改时间。本次对应 `DUTrack_ep0100.pth.tar`。本次使用 `configs/gasa/adaptive_1.25.json`：纬度自适应 LAPS（alpha_max=1.25）加 SASC Periodic Bilinear。在 `data/final_V2/test` 全集上使用八卡（0–7）推理，结果输出到 `results/GASA/z_trained_final/DUTrack_GASA`。

可通过 `GASA_GPU_IDS` 和 `GASA_OUTPUT` 更改 GPU 或结果目录。输出目录需为空。完成后自动生成 `predictions.json`、`diagnostics.json`、`metrics/summary.json` 和 `metrics/metrics.csv`，同时保存配置、权重哈希、源码快照与逐卡日志。

## 通用入口与检查

`bash run_gasa.sh --checkpoint /absolute/checkpoint.pth.tar --output /new/output --split test --gpus 0,1,2,3,4,5,6,7` 支持其他明确指定的完整 tracker 权重。通用入口未指定 checkpoint 时仍使用其官方预训练默认值；本次训练后实验使用上面的 `run_trained_gasa.sh`。

```bash
../../../.venvs/dutrack_gasa/bin/python -m unittest discover -s tests_gasa -v
```
