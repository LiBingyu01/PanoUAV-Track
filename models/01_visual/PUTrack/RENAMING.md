# PUTrack 重命名与复现

PUTrack 由 `models/01_visual/OSTrack_GASA` 整理而来。网络仍基于 OSTrack，
Search Branch 使用原有 LAPS 和 SASC；此次仅修改代码命名与运行路径。
保留上游版权与许可证。旧代码目录保留供历史脚本和实验溯源使用。

| 原名称 | 新名称 |
|---|---|
| `gasa` Python 包 | `putrack` |
| `GASAConfig` | `PUTrackConfig` |
| `lib.models.ostrack.ostrack.OSTrack` | `lib.models.putrack.putrack.PUTrack` |
| `lib.test.tracker.ostrack.OSTrack` | `lib.test.tracker.putrack.PUTrack` |
| `build_ostrack` | `build_putrack` |
| `experiments/ostrack`、`lib/config/ostrack` | `experiments/putrack`、`lib/config/putrack` |
| `OSTrackActor` | `PUTrackActor` |
| `run_gasa.sh`、`train_gasa.sh`、`ablate_gasa.sh` | 对应 `*_putrack.sh` |
| 结果 method/model=`OSTrack_GASA` | `PUTrack` |
| 结果配置字段 `gasa` / 协议 `gasa-v1` | `putrack` / `putrack-v1` |

网络参数名及张量形状不变，直接以 `strict=True` 加载原 checkpoint 的 `net`。
保留默认权重路径 `checkpoints_pretrained/OSTrack/OSTrack_ep0300.pth.tar`、
上游编码器路径与训练初始化策略；这些标识记录权重来源，不是漏改的 PUTrack 入口。
`lib/models/ostrack/__init__.py` 仅供旧 LAPS/SSFM 对照验证工具兼容导入。

复测从下列历史结果的 `config.json` 读取确切权重和配置：

| 实验 | 历史结果 | LAPS αmax | OpenCV | GPU 数量 |
|---|---|---:|---|---:|
| 训练后 | `results/GASA/z_trained_final/OSTrack_GASA` | 1.25 | 4.12.0 | 8 |
| 零样本 | `results/GASA/zero_shot_final/OSTrack_GASA` | 1.50 | 4.11.0 | 4 |

两组均为 ε=0.20、Periodic Bilinear，使用 `data/final_V2/test` 全部目标。
训练后权重是原有 `OSTrack_ep0095.pth.tar`，零样本是 `OSTrack_ep0300.pth.tar`；
不会重新挑选权重。SHA-256、完整配置、逐帧差异及指标差异存入
`results/PUTrack/comparison`。

在项目根目录运行：

```bash
.venvs/visual_tracking/bin/python scripts/run_putrack_reproduction.py
```

输出目录必须为空：`results/PUTrack/z_trained_final/PUTrack` 和
`results/PUTrack/zero_shot_final/PUTrack`。脚本依次运行两组，保留历史 GPU 分片数，
并分别设置 OpenCV 版本。OpenCV 4.11 和 Shapely 的额外依赖安装在隔离目录
`.venvs/putrack_opencv411` 和 `.venvs/putrack_runtime_deps`。

原有 21 项几何、跟踪及评测测试的运行命令（项目根目录）：

```bash
PYTHONPATH="$PWD/.venvs/putrack_runtime_deps:$PWD/models/01_visual/PUTrack" \
  .venvs/visual_tracking/bin/python -m unittest discover \
  -s models/01_visual/PUTrack/tests -v
```
