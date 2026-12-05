# LETrack 接入 PanoUAV-Track

官方仓库为 https://github.com/GXNU-ZhongLab/LETrack，固定 commit
`61509ab273090c637703a31f9518e17f59f62c63`。上游模型、时序记忆、跟踪代码和 YAML 保持原样；本项目在外层注册模型、传入绝对权重路径，并提供骨干权重目录链接。

## 目录与配置

| 内容 | 项目根目录下的路径 |
|---|---|
| 官方代码 | `models/01_visual/LETrack` |
| 完整官方 tracker | `checkpoints_pretrained/LETrack/LETrack_ep0298.pth.tar` |
| 骨干初始化依赖 | `checkpoints/LETrack/pretrained_networks/deit_tiny_distilled.pth` |
| 原生配置 | `models/01_visual/LETrack/experiments/letrack/baseline_WOCE.yaml` |
| Python | `.venvs/visual_tracking/bin/python` |
| 完整测试启动器 | `scripts/run_letrack_pretrained.sh` |
| 输出 | `results/zero-shot_final/01_visual/LETrack` |

原生构造函数虽然名为 `vit_base_patch16_224`，实际创建的是 192 维、12 层、3 个注意力头的 Tiny 规模骨干，不能仅根据函数名称将其写为 ViT-Base。模板 128×128、因子 2；搜索图 256×256、因子 4；原生历史表示长度 16。

## 运行

从项目根目录：

```bash
bash scripts/run_letrack_pretrained.sh
```

默认使用 GPU 0–7，按目标任务分成八份，每个目标的所有帧按顺序处理。可通过 `GPU_IDS` 和 `OUT_ROOT` 更改设备与输出目录：

```bash
GPU_IDS=0 OUT_ROOT=/path/to/new-output bash scripts/run_letrack_pretrained.sh
```

启动器直接读取 `data/final_V2/test`，不要求数据集审计报告，不进行全数据集修整或重新训练。分片每完成 5 个目标原子保存进度；相同配置可恢复已有分片，不兼容的配置会被拒绝。阶段和日志见 `orchestration/status.json`、`orchestration/run.log`、`logs/test.shard-*.log`。

## 实际推理协议

使用与其他 source-planar 零样本基线一致的 `source-planar-v1`：RGB 图像、首帧可见真值的平面外接框初始化、原生搜索裁剪和 padding、原生边界裁剪及历史记忆更新。后续帧不向跟踪器提供真值。未启用 GASA、LAPS 或周期搜索裁剪。

完整 tracker 使用原生 `strict=True` 加载。共用工厂提供已有的 PyTorch 2.6 旧 checkpoint 兼容处理和 Python 旧 API 兼容处理；不改变模型架构。每个任务重新初始化跟踪器和时序状态，避免目标间记忆污染。

评分使用本项目 circular IoU 和周期水平中心距离。AUC 使用 `0,0.05,...,1` 的梯形积分，零阈值严格 `IoU>0`；PNorm 使用 `0,0.01,...,0.5` 曲线面积归一化；PAng 为角误差 ≤3°。精度排除初始化及不可见 GT 帧，目标等权平均。AUCC 使用跨缝目标完整有效轨迹，AUCS 使用同一组目标各自的跨缝帧，再按目标平均。

FPS 沿用已有通用评测器：有效计分帧数除以各目标计时之和。计时包含初始化和逐帧 tracker 调用，排除图像解码、模型构造与文件保存；逐帧调用也会处理不可见 GT 帧。该计数口径不是八卡总吞吐量，也不是官方 RTX2080Ti 速度结果，且与 GASA 专用评测器的计时口径不同。

## 验证与复现

`reports/visual_pretrained_smoke/LETrack.json` 包含四个真实 40 帧样例、严格加载信息、历史表示形状和状态重置检查。检查环境为 Python 3.11.15、PyTorch 2.6.0+cu124、torchvision 0.21.0+cu124、timm 0.6.13、OpenCV 4.12.0。

独立短序列检查命令：

```bash
CUDA_VISIBLE_DEVICES=0 .venvs/visual_tracking/bin/python scripts/smoke_visual_pretrained.py \
  --model LETrack --checkpoint checkpoints_pretrained/LETrack/LETrack_ep0298.pth.tar \
  --variant baseline_WOCE --frames 40 --data-root data/final_V2
```

完整评测的来源、权重哈希和代码快照保存在结果目录的 `orchestration/`。
最终逐帧预测为 `predictions/LETrack/test.json`，基础指标为
`evaluations/LETrack/test.json`，五项精度及逐目标表为 `five_metrics/`。

2026-10-19 的完整测试已成功结束：569 个序列、796 个目标，792 个目标具有有效跟踪帧，316 个跨缝目标。AUC/PNorm/PAng/AUCC/AUCS 为 74.31/79.01/83.25/63.35/57.65，沿用基线口径的 FPS 为 106.17；有效帧无缺失预测。汇总文件 `summary.json` 和六项指标 LaTeX 文件 `metrics.tex` 位于上述结果目录。
