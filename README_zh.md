# PanoUAV-Track

## 面向真实场景的全景无人机目标跟踪

<p align="center">
  <a href="https://arxiv.org/abs/2611.27383"><img src="https://img.shields.io/badge/Paper-arXiv-b31b1b.svg" alt="论文"></a>
  <a href="https://huggingface.co/datasets/kkk2026/PanoUAV-Track"><img src="https://img.shields.io/badge/Dataset-Hugging%20Face-ffd21e.svg" alt="数据集"></a>
  <a href="https://github.com/LiBingyu01/PanoUAV-Track"><img src="https://img.shields.io/github/stars/LiBingyu01/PanoUAV-Track?style=social" alt="GitHub stars"></a>
</p>

<p align="center"><a href="README.md">English README</a> · <a href="https://libingyu01.github.io/PanoUAV-Track/">项目主页</a> · <a href="https://arxiv.org/abs/2611.27383">论文</a></p>

PanoUAV-Track 是一个面向**无人机全景相机单目标跟踪**的数据集、评测协议与代码库。每一帧覆盖完整的
`360° × 180°` 视场，并以等距柱状投影（Equirectangular Projection，ERP）图像表示。仓库提供统一的数据接口、几何感知评测协议、多类跟踪器适配、训练与推理入口，以及
**PanoUAV-Tracker（PUTrack）**。

<p align="center">
  <img src="assets/overview.png" alt="透视无人机、地面全景和全景无人机跟踪对比" width="100%">
</p>

该基准刻画了透视跟踪器迁移到全景无人机跟踪时的性能差距。目标会随纬度产生尺度变化，能够连续穿过 ERP 接缝，并可能出现在任意方位角和俯仰角。数据集与 PUTrack 共同提供可复现的全景跟踪研究基础。

## 📢 最新动态

- **2026-11-20：** PanoUAV-Track 论文发布至 arXiv。
- **2026-12-05：** 发布统一数据、评测、模型适配和 PUTrack 运行代码。

## 🌟 项目亮点

- **全景无人机跟踪基准：** 1,895 个序列、507,961 帧和 2,872 个标注目标，覆盖真实白天、真实夜间和仿真飞行。
- **两种目标指定方式：** 视觉初始化和自然语言描述，并共享同一套真值轨迹。
- **几何感知评测：** 支持循环 ERP IoU、Success AUC、归一化精度、球面角度精度和接缝鲁棒性。
- **PUTrack：** 兼容 OSTrack 的几何感知跟踪器，通过 Geometry-Aware Search Adapter（GASA）结合纬度自适应搜索和接缝周期采样。
- **可复现实验：** 每次运行记录数据划分、协议、权重、源码版本和输出目录。

## 🛰️ PanoUAV-Track 基准

数据流程结合真实 8K 全景无人机视频和仿真数据。跟踪片段经过目标选择、自动传播、逐帧人工修正和指代表达式标注等步骤生成。

<p align="center">
  <img src="assets/dataset-construction.png" alt="PanoUAV-Track 数据构建流程" width="100%">
</p>

| 属性 | 数值 |
|---|---:|
| 观测形式 | `360° × 180°` 等距柱状投影 |
| 序列数 | 1,895 |
| 帧数 | 507,961 |
| 标注目标数 | 2,872 |
| 真实白天序列 | 951 |
| 真实夜间序列 | 606 |
| 仿真序列 | 338 |
| 目标指定 | 视觉、语言、视觉-语言联合 |

ERP 图像在水平方向具有周期性。球面上连续运动的目标可能被分割到图像的左右边界，普通平面 IoU 会将正确预测误判为错误。统一评测器因此使用循环几何，同时报告图像空间和球面空间指标。

<p align="center">
  <img src="assets/difficulty.png" alt="投影畸变、位置跳变与 ERP 接缝分裂" width="100%">
</p>

## 🚀 PanoUAV-Tracker（PUTrack）

PUTrack 保留 OSTrack 的网络、损失和权重格式，仅在搜索分支中加入几何处理：

1. **纬度自适应图像块采样（LAPS）：** 目标靠近极区时扩大水平方向搜索范围，补偿 ERP 畸变。
2. **接缝感知搜索裁剪（SASC）：** 通过周期双线性采样，在目标跨越 ERP 接缝时构造连续搜索区域。
3. **几何一致坐标恢复：** 将网络预测映射回 ERP 坐标，不改变原生跟踪器接口。

<p align="center">
  <img src="assets/method.png" alt="PUTrack 与 GASA 总体框架" width="100%">
</p>

论文在官方测试集上报告了以下结果：

| 设置 | 跟踪器 | AUC (%) | 接缝 AUC<sub>C</sub> (%) | 接缝 AUC<sub>S</sub> (%) | FPS |
|---|---|---:|---:|---:|---:|
| 零样本 | OSTrack | 75.00 | 63.81 | 57.92 | 143.74 |
| 零样本 | **PUTrack** | **84.75** | **86.52** | **85.92** | 112.73 |
| 域内训练 | OSTrack | 77.15 | — | 56.34 | — |
| 域内训练 | **PUTrack** | **86.57** | — | — | 112.73 |

在相同 OSTrack 权重下，零样本 PUTrack 将 AUC 提升 **9.75 个百分点**，并显著减小 ERP 边界附近的性能下降。完整模型对比、消融实验和透视到球面泛化分析请参考论文。

## 📦 资源链接

| 资源 | 链接 |
|---|---|
| 论文 | [arXiv:2611.27383](https://arxiv.org/abs/2611.27383) |
| 项目主页 | [libingyu01.github.io/PanoUAV-Track](https://libingyu01.github.io/PanoUAV-Track/) |
| 数据集 | [Hugging Face 数据集](https://huggingface.co/datasets/kkk2026/PanoUAV-Track) |
| PUTrack 权重 | [PanoUAV-Track_PUTrack](https://huggingface.co/kkk2026/PanoUAV-Track_PUTrack) |
| 其他零样本权重 | [PanoUAV-Track_OtherModel_noft](https://huggingface.co/kkk2026/PanoUAV-Track_OtherModel_noft) |
| 微调权重 | [PanoUAV-Track_OtherModel_ft](https://huggingface.co/kkk2026/PanoUAV-Track_OtherModel_ft) |

数据集和权重需要单独下载，仓库不会将它们提交到 Git 历史。部分 Hugging Face 权重仓库可能需要账号所有者授权访问。

## 🛠️ 安装

公共工具需要 Python 3.9 或更高版本。各原生跟踪器保留自己的 PyTorch/CUDA 依赖和环境说明，详见 `models/`。

```bash
git clone https://github.com/LiBingyu01/PanoUAV-Track.git
cd PanoUAV-Track
python -m venv .venv
source .venv/bin/activate
python -m pip install -r release/requirements-eval.txt
python -m pip install -r requirements-tools.txt
```

将 `final_V2` 数据集恢复到 `data/final_V2/`，也可以通过 `--data-root` 指定其他路径。

## ⬇️ 下载权重

将发布的文件下载到本地 checkpoint 目录：

```bash
python tools/download_release_weights.py --repo PUTrack
python tools/download_release_weights.py --repo OtherModel_noft
python tools/download_release_weights.py --repo OtherModel_ft

# 根据需要下载 backbone 和辅助初始化文件：
python tools/download_release_weights.py --initialization
```

只有在权重使用 PanoUAV 训练集训练，并通过验证集选择后，实验才会标记为 fine-tuned。SAM2.1、SAM2Long 和 SAM3.1 在本版本中仅支持推理。

## ▶️ 直接推理

统一入口支持指定模型、实验设置、数据划分、GPU 和输出目录。完整测试前可先运行短 smoke test：

```bash
python tools/infer.py --model PUTrack --regime zero_shot \
  --data-root data/final_V2 --split val --gpus 0 --max-tasks 2 \
  --output runs/putrack_smoke

python tools/infer.py --model OSTrack --regime zero_shot \
  --data-root data/final_V2 --split test --gpus 0,1 \
  --output runs/ostrack_zero_shot
```

`--max-tasks` 仅用于检查运行环境，不构成正式基准结果。原生跟踪器接收原始 RGB 帧和协议规定的初始提示，统一评测器负责计算循环 ERP 指标。

## 🔧 微调训练

公共入口负责 train → validation 选择最优 checkpoint → test 的流程，同时保留各原生网络、损失、优化器和 checkpoint 格式。

```bash
python tools/finetune.py --model OSTrack --data-root data/final_V2 \
  --gpus 0,1,2,3 --epochs 100 --output runs/ostrack_ft

# 单 epoch 环境检查：
python tools/finetune.py --model OSTrack --data-root data/final_V2 \
  --gpus 0 --smoke --output runs/ostrack_smoke
```

当前支持 DTPTrack、DUTrack、JointNLT、MVLM、ORTrack、OSTrack、SGLATrack、UETrack 和 UVLTrack。基础模型仅支持推理。模型所需 CUDA 扩展应按照上游环境安装。

## 📏 评测协议

`pano_track/` 和 `configs/` 中的公共实现提供：

- `AUC`：基于循环 ERP IoU 的 Success AUC；
- `PNorm`：归一化中心点精度；
- `PAng`：球面角度精度；
- `AUC_C` 与 `AUC_S`：全轨迹和接缝帧鲁棒性；
- `FPS`：按照协议排除帧读取得到的跟踪吞吐率。

保存的预测结果无需加载模型即可重新评分。协议细节、数据划分和输入限制请参阅 [`docs/DATA_PROTOCOL.md`](docs/DATA_PROTOCOL.md) 与 [`configs/protocols.json`](configs/protocols.json)。

## 🗂️ 仓库结构

```text
PanoUAV-Track/
├── configs/                 # 固定协议、模型接口和训练任务
├── data/                    # 数据集占位目录和本地清单
├── docs/                    # 基准、训练和模型文档
├── models/                  # 相互隔离的上游跟踪器命名空间
├── pano_track/              # 公共数据、几何、适配器和指标
├── scripts/                 # 数据准备、评测和训练脚本
├── tests/                   # 协议和几何单元测试
├── tools/                   # 发布级推理与微调入口
├── weights/                 # 已发布权重清单
└── assets/                  # README 使用的论文图示
```

## 📚 引用

```bibtex
@article{li2026panouavtrack,
  title         = {{PanoUAV-Track}: Full-Spherical {UAV} Visual Tracking in the Wild},
  author        = {Li, Bingyu and Yang, Lichang and Zhao, Zhiyuan and Gao, Junyu and Li, Xuelong},
  journal       = {arXiv preprint arXiv:2611.27383},
  year          = {2026},
  eprint        = {2611.27383},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV}
}
```

## 📄 许可证与致谢

PanoUAV-Track 公共 glue code 使用 MIT License。上游跟踪器、依赖和权重继续遵循各自的原始许可证，相关说明保存在各模型目录，并汇总于 `THIRD_PARTY_NOTICES.md` 和 `manifests/download.lock.json`。

`assets/` 中的图示来自 PanoUAV-Track 论文，并依据论文的 CC BY 4.0 许可使用。项目感谢开源跟踪、分割和基础模型社区提供的实现与工具。
