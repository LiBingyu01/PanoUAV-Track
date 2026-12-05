# DUTrack GASA inference

GASA 推理入口位于当前独立 DUTrack_GASA 目录。`lib/test/tracker/dutrack_gasa.py` 继承原生
DUTrack 的初始化、语言生成与记忆模板选择，网络结构和完整 tracker 权重不变。
`gasa/laps.py`、`gasa/sasc.py`、`gasa/settings.py` 与工作区 OSTrack_GASA 对应文件一致。

- LAPS：根据上一帧预测中心纬度扩大 search 宽度，默认 `alpha_max=1.5`。
- SASC：默认水平周期双线性采样，上下黑色 padding，横纵独立逆映射。
- 跨缝预测保存为圆周 `[x,y,w,h]` 和可见 `segments`，允许 `x+w > W`。
- 初始模板与在线记忆模板使用原生 constant padding；在线模板将圆周中心归一化，
  避免把跨缝模板中心放到图像之外。模板不启用 LAPS 或周期采样。
- 保留 DUTrack 的类别条件 BLIP 描述生成、原生更新频率、时间 query 和模板记忆。
  不将数据集自由文本 caption 替换为上游并不支持的提示入口。
- 每个新目标清空时间 query。可选 dual-view 对照的两个候选共用上一帧 query，
  仅提交选中候选的 query，且一帧只更新一次记忆。
- 严格加载 `checkpoints_pretrained/DUTrack/DUTrack_ep0045.pth.tar` 的全部 net 参数。
  BERT/BLIP 依赖从 `checkpoints/DUTrack/pretrained_models` 加载，离线运行。

默认解释器：项目根目录 `.venvs/dutrack_gasa/bin/python`。该隔离环境继承现有
CUDA PyTorch 与语言追踪依赖，单独固定 `requirements-gasa.txt` 中的兼容版本。
可通过 `GASA_PYTHON` 覆盖解释器。

从当前目录运行（output 必须为新目录）：

```bash
./run_gasa.sh --config configs/gasa/default.json --split test --gpus 0,1,2,3 \
  --checkpoint ../../../checkpoints_pretrained/DUTrack/DUTrack_ep0045.pth.tar \
  --output ../../../results/GASA/DUTrack_test_20261015

# 短跑标记 partial，不能作为完整测试指标。
./run_gasa.sh --split val --gpus 0 --max-tasks 1 --max-frames 8 --visualize 2 \
  --output ../../../results/GASA/DUTrack_smoke_new

# 回归检查：原生 DUTrack 与关闭 GASA 的逐帧框一致；重新初始化后结果一致。
../../../.venvs/dutrack_gasa/bin/python -m unittest discover -s tests_gasa -v
HF_HUB_OFFLINE=1 ../../../.venvs/dutrack_gasa/bin/python -m gasa.validate \
  --output ../../../results/GASA/DUTrack_validation_new
```

默认数据：`data/final_V2/test`，四卡按目标分片，每卡一个独立进程。初始化后跟踪只接收
图像和类别，不接收未来 GT。BLIP 使用完整当前图像，与原生 DUTrack 一致。

输出包括 `config.json`（配置、权重/依赖/源码哈希、worker PID、最终状态）、
`source_snapshot/`、`logs/worker-*.log`、`shards/*.json`（每个目标完成后原子落盘）、
`events/`（跨缝诊断）、`predictions.json`、`diagnostics.json` 和 `metrics/summary.json`。
完成后自动合并并评分，AUC/PNorm/PAng/AUCC/AUCS 口径沿用 OSTrack_GASA。
FPS 包括语言生成、记忆更新和全部 track 工作；共享 GPU 时仅反映本次实际运行速度。

`--set laps.enabled=false --set sasc.enabled=false` 关闭两模块。
参考实现中的全部 SASC 对照也可选择；本次主推理使用一个 search、一次 tracker forward。
`--visualize 0` 为正式推理默认值。
