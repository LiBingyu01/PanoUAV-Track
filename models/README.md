# PanoUAV-Track models

各原生模型的版本见 `../manifests/download.lock.json`，输入和基线接口见
`../configs/model_interfaces.json`。原生网络保留在各自目录，不在同一 Python
进程混用不同仓库的 `lib` 包。

统一推理速度测试见 [FPS 结果与协议](../results/FPS_fair/README.md)。
测试覆盖本目录的全部模型实现，使用同一张 H100、相同的三个测试片段、
batch=1 和三次重复，计入预处理、模型执行、在线更新与输出恢复。
每组保留实际计算精度；SAM2Long 单独标注为离线序列吞吐。
入口为 `../scripts/benchmark_fps.py`，汇总脚本为 `../scripts/summarize_fps.py`。

## GASA / PUTrack

| 方法 | 代码目录 | 入口 | 结果目录（相对项目根目录） |
|---|---|---|---|
| MCITrack + GASA | `01_visual/MCITrack_GASA` | `run_gasa.sh` | `results/GASA_othermodel/MCITrack_GASA` |
| ODTrack + GASA | `01_visual/ODTrack_GASA` | `run_gasa.sh` | `results/GASA_othermodel/ODTrack_GASA` |
| ORTrack + GASA | `01_visual/ORTrack_GASA` | `run_gasa.sh` | `results/GASA_othermodel/ORTrack_GASA`、`results/GASA_othermodel/z_trained_final/ORTrack_GASA` |
| PUTrack | `01_visual/PUTrack` | `run_putrack.sh` | `results/PUTrack/{zero_shot_final,z_trained_final}/PUTrack` |
| OSTrack + GASA（原名） | `01_visual/OSTrack_GASA` | `run_gasa.sh` | `results/GASA/{zero_shot_final,z_trained_final}/OSTrack_GASA` |
| DUTrack + GASA | `03_vision_language/DUTrack_GASA` | `run_gasa.sh` | `results/GASA/{zero_shot_final,z_trained_final}/DUTrack_GASA` |

新增的 MCITrack、ODTrack 和 ORTrack 版本仅在 search branch 接入 LAPS/SASC：
纬度自适应 LAPS 使用 `epsilon=0.20, alpha_max=1.25`，SASC 使用 periodic bilinear。
网络结构、完整预训练权重和原生模板更新策略保留；模板裁剪时将水平中心表示到
图像范围内。每个目标初始化均清空时序 token、隐藏状态和模板记忆，禁止目标间串扰。
其注册信息和权重配置见 `../manifests/gasa_models.json`。

三种方法使用官方 epoch 300 完整权重进行 zero-shot 推理；ORTrack 另使用原训练实验
在验证集上选中的 epoch 90。当前没有可用的 MCITrack/ODTrack 本数据集训练后权重。
DUTrack 直接引用既有结果，其 zero-shot 的 `alpha_max=1.5`，训练后为 `1.25`；
不能将既有 zero-shot 结果标为 `alpha_max=1.25`。

在项目根目录按保存的配置复现单个实验：

```bash
python release/reproduce.py infer gasa_other/zero_shot/MCITrack_GASA --gpus 0 --output /tmp/panouav-mcitrack-gasa
```

完整实验名称可通过 `python release/reproduce.py list` 查看。为每次运行指定新的输出目录。
单个模型也可调用其 `run_gasa.sh`，使用 `--checkpoint`、`--variant`、`--data-root`、
`--gpus`、`--output` 指定参数。ORTrack 需要 timm 1.0.9；MCITrack/ODTrack 使用 timm 0.6.13。
