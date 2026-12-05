# PUTrack

由本工作区 OSTrack_GASA 重命名整理为 PUTrack，基于 OSTrack 网络和 LAPS/SASC 搜索分支适配。使用同一套 OSTrack
预训练权重和原始 template，**只修改 search 的采样与逆映射**，无需重新训练。
原 LAPS、SSFM 目录与历史结果不变。

## 两个独立算法文件

- `putrack/laps.py`：LAPS 只计算水平倍率；关闭时 alpha=1。
- `putrack/sasc.py`：SASC 构造搜索图，处理边界并映射回 ERP；不计算纬度倍率、不调用网络。
- `lib/test/tracker/putrack.py`：组合模块及网络推理。主方法只把一个完整 search 输入模型一次。
- `putrack/settings.py`：独立开关、参数类型与取值校验。
- `putrack/run_benchmark.py`：val/test 推理、GPU 分片、源代码快照、预测、诊断、评测。
- `putrack/ablations.py`：22 个固定预设、验证集选参、三张 LaTeX 表。

一帧流程：上一帧预测框 → LAPS 决定 alpha → 未折返的搜索矩形
→ SASC 将越过左右边界的真实像素按空间顺序拼成一个整体 → resize 到模型尺寸
→ 一次 PUTrack forward → 按横纵独立缩放比例还原 → 圆周 ERP 框。

跨缝框用 `[x,y,w,h]` 表示，`0 <= x < W` 且允许 `x+w > W`。保存预测时同步输出
两段 `segments`。下一帧用 `(x+w/2) % W` 找搜索中心，不会把跨缝物体变成覆盖全图的大框。
训练/模型特征结构不变。可选 `padding_reference.png` 只用于可视化，不会参与第二次推理。

## 环境和启动

默认沿用已存在的 `.venvs/visual_tracking/bin/python`。S5 的额外依赖是 Shapely，
其他环境先安装 PUTrack 原有依赖，再安装 `requirements-putrack.txt`。
可通过 `PUTRACK_PYTHON=/path/to/python` 指定解释器。默认 checkpoint：
`checkpoints_pretrained/OSTrack/OSTrack_ep0300.pth.tar`，严格加载完整 net 权重。

以下从 `PUTrack` 目录运行。所有 output 使用新目录，避免覆盖已有实验：

```bash
# Full PUTrack，短跑检查。partial 结果不会被导入正式表格。
./run_putrack.sh --config configs/default.json --split val --gpus 0 \
  --max-tasks 2 --max-frames 8 --visualize 2 \
  --output /lby_data01/zhaozy/lby/PanoUAV-Track/results/PUTrack/my_smoke

# Full PUTrack 完整推理及评分
./run_putrack.sh --config configs/default.json --split test --gpus 0,1,2,3 \
  --output /lby_data01/zhaozy/lby/PanoUAV-Track/results/PUTrack/full_putrack_test

# 覆盖 JSON 参数；严格检查未知参数。开关使用 true/false。
./run_putrack.sh --config configs/default.json --split val --gpus 0 \
  --set laps.enabled=false --set sasc.method=periodic_bilinear \
  --output /lby_data01/zhaozy/lby/PanoUAV-Track/results/PUTrack/sasc_only_val
```

其他输入：`--checkpoint`、`--variant`、`--data-root`、`--device cpu`、`--task-id`（可重复）。
`--max-frames N` 指初始化后的 N 个跟踪帧。`--max-tasks`/`--max-frames`/`--task-id`
均使结果标记为 partial，不能用于正式验证集选参或正式表格。`--visualize N` 每个 worker
首个目标最多保存 N 帧 crop/原图框/几何 JSON，包含额外拷贝开销，正式测 FPS 时设为 0。

## 参数及消融 1

默认配置是 Full PUTrack，`alpha_max=1.50` 继承旧 LAPS 默认值，**不是本次验证集选出的最优值**。

| 参数 | 默认值 | 含义 |
|---|---|---|
| `laps.enabled` | true | LAPS 独立开关，false 强制 alpha=1 |
| `laps.strategy` | latitude_adaptive | `fixed` 或 `latitude_adaptive` |
| `laps.fixed_alpha` | 1.25 | 固定水平倍率，>=1 |
| `laps.alpha_max` | 1.50 | 自适应倍率上限，>=1 |
| `laps.epsilon` | 0.20 | cos 下界，(0,1] |
| `sasc.enabled` | true | false 强制原始 constant padding |
| `sasc.method` | periodic_bilinear | 下表七种方法 |
| `sasc.dual_psr_margin` | 0.0 | S6 第二路 PSR 必须高出的绝对差值，>=0 |
| `sasc.dual_min_support` | 0.5 | S6 候选框有效图像覆盖率门槛，[0,1] |
| `sasc.bfov_projection` | auto | auto / perspective / spherical |

| configs/components | LAPS | SASC |
|---|---|---|
| baseline.json | 关 | 关 |
| laps.json | 开，自适应 | 关 |
| sasc.json | 关 | 开，Periodic Bilinear |
| full_putrack.json | 开，自适应 | 开，Periodic Bilinear |

LAPS 从**上一帧预测中心**计算 `phi=pi/2-pi*cy/H`，
`alpha=min(alpha_max, max(1, 1/max(abs(cos(phi)),epsilon)))`。
`base=ceil(sqrt(w*h)*search_factor)`，搜索高为 base，宽为 round(alpha*base)。
拉伸至方形网络输入后用独立的 rx、ry 逆映射，不会误用单一缩放系数。

## 消融 2：固定倍率 / 纬度自适应

`configs/expansion/` 已包含 Fixed 1.00、1.10、1.20、1.25、1.30、1.40、1.50；
Adaptive alpha_max 1.25、1.50、1.75、2.00。全组都开启 SASC Periodic Bilinear。

推荐先完整 val，冻结选择，再 test。默认 run 只生成可审查的计划；加 `--execute` 即顺序
执行所有配置，每个配置按 `--gpus` 分片，避免多个配置相互抢卡影响速度比较。

```bash
PUTRACK_RESULTS=/lby_data01/zhaozy/lby/PanoUAV-Track/results/PUTrack/ablation_v1

# 1. 验证集参数网格
./ablate_putrack.sh run --suite expansion --split val --results "$PUTRACK_RESULTS" \
  --gpus 0,1,2,3 --execute

# 2. 分别选择 fixed / adaptive 的 val AUC 最优值，平局选较小倍率
./ablate_putrack.sh select --results "$PUTRACK_RESULTS" --output "$PUTRACK_RESULTS/selection.json"

# 3. 测试 22 组；组件组 LAPS/full 使用上面选出的 adaptive 参数
./ablate_putrack.sh run --suite all --split test --results "$PUTRACK_RESULTS" \
  --selection "$PUTRACK_RESULTS/selection.json" --gpus 0,1,2,3 --execute

# 4. 生成 components.tex / expansion.tex / seam.tex 和机器可读 rows.json
./ablate_putrack.sh tables --results "$PUTRACK_RESULTS" --output "$PUTRACK_RESULTS/tables"
```

也可单独选择 `--suite components`、`expansion`、`seam`。完整 expansion/all test
要求验证集选择文件；短跑限制模式可直接测试。选择器拒绝 partial、缺少配置、混用权重/
源码/数据集、不同于预先规定的参数网格。选择文件保存完整网格、val 指标和结果哈希。
表 2 是预先固定网格的 test 分析，参数优选只读 val，不从 test 再挑最优。
组件组不传 selection 时使用明确给定的默认 1.50，不宣称已完成验证集选参。

原始示例的表 2 列数不一致已修正：`ll|rrrr`，每行正好 Test AUC 和三个区域分数。
未运行/不完整/开启调试可视化的结果显示 `--`，不会填入旧 SSFM 指标。

## 消融 3：七种边界方法

`configs/seam/` 中所有配置 LAPS 均关闭，template 均为原始 template。

| ID | method | 行为 | 正常 forward 数 |
|---|---|---|---|
| S0 | constant | 原始黑色 padding | 1 |
| S1 | replicate | 水平边缘像素复制 | 1 |
| S2 | reflection | 水平 BORDER_REFLECT_101 镜像，不重复端点 | 1 |
| S3 | periodic_nearest | x mod W 读取真实跨缝内容，最近邻 resize | 1 |
| S4 | periodic_bilinear | x mod W 读取真实跨缝内容，双线性 resize | 1 |
| S5 | bfov | 360VOT 官方 BFoV 局部重投影与逆映射 | 1 |
| S6 | dual_view | original + periodic 两个独立候选，按实际响应选择 | 1–2 |

S0–S4 都只讨论**左右边界**；上下仍为黑色填充，不上下环绕。S0 刻意保留原始
PUTrack 右/下 `+1` padding 规则。Periodic 的缝内普通帧保留原始 crop；跨缝时按真实
整数裁剪起点逆映射，沿用已统一的 SSFM。S3 的最近邻 resize 在全部帧生效，S4 全部帧
用双线性；这是插值策略整体比较，不是只改变接缝处的一个像素。

S5 来自 [360VOT 官方仓库](https://github.com/HuajianUP/360VOT)，固定 commit
`a729a743d3f5c43c4ab409189620ceb35dda18d1`，许可证和适配说明在
`third_party/vot360/README.md`。实际调用 `crop_bfov` / `localBbox2Bbox`，未用 ERP
周期裁剪冒充 BFoV。FOV 由搜索宽高对应的 ERP 角度计算并限制在 360/180 度，auto 在
任一 FOV >90 度时使用官方球面投影，否则透视投影；保留官方最近邻及 W-1/H-1 像素约定。
这是一项明确实现的 360VOT-style 对照，不等同于复现 360VOT 论文的跟踪结果。

S6 仅在上一帧预测对应的 search 跨左右缝且第二张图有效、不同于原图时再 forward。
两个候选共用相同权重、template、搜索矩形和 Hann 窗。选择规则：

1. 解码响应峰值对应的框，计算框中有效像素比例（padding 和超出视图的面积计无效）。
2. 只一项达到 `dual_min_support` 时选择该项。
3. 两项都有效时，比较 Hann 后响应图的 PSR：峰值周围 5×5 区域排除后，
   `(peak - sidelobe_mean) / max(sidelobe_std,1e-6)`。
4. 只有第二路 PSR 大于原路 PSR + margin 才选第二路；平局或两者均不满足门槛保留原路。

PSR 是常见响应可靠性启发式，不是校准后的正确率；门槛未宣称最优，若调整只在 val 上进行。
`events/*.json` 记录每个接缝风险帧的两路 peak/PSR/support、选择原因、实际 forward
次数、逐路耗时和第二视图额外耗时。`metrics/summary.json` 汇总第二次 forward 比例、
平均 forward/帧、第二路选中次数和每帧额外毫秒，最终优劣需完整实验判断。

## 指标与输出

- AUC、PNorm、PAng 直接调用项目现有 `pano_track.metrics`，按有效目标等权平均。
- AUCC：GT 初始化后有可见跨缝帧的目标，其完整有效轨迹 AUC 等权平均。
- AUCS：在同一组目标中先算各目标跨缝帧 AUC，再按目标平均。
- 区域由 GT 圆周框中心纬度划分：Equator |phi|<30°，Middle 30°≤|phi|<60°，Polar ≥60°。
  区域 AUC 沿用 `tools/Geometry_aware_analysis.py` 的**帧汇总**口径，与全局目标宏平均
  权重不同；统一实验间协议，不把两种平均混为一谈。
- 空子集输出 null / `--`。初始化及不可见 GT 帧不参与跟踪精度。
- FPS = 所有实际跟踪帧数 / GPU 同步后的 track() 总耗时，包括采样、预处理、全部 forward、
  候选判断、逆映射、诊断。排除初始化、每 worker 两帧预热、读图和落盘。
  多 GPU 用各 shard 时间之和，报告单实例累计速度，不把并发吞吐混作 FPS。
- `build_inference_task` 去除未来 GT；仅评分阶段访问后续标注。
- 每次运行保存实际开关/参数、checkpoint SHA256、源码 SHA256/快照、数据集签名、选择范围。
  GT 初始跨缝框仍按项目既有视觉协议转成 planar envelope，所有方法相同；不额外改 template。

结果目录：`config.json`、`predictions.json`、`diagnostics.json`、`events/`、
`logs/`、`source_snapshot/`、`metrics/summary.json`、可选 `visualizations/`。
可复算：`python -m putrack.evaluate --run /absolute/run/path`。

## 验证

```bash
PUTRACK_PYTHON=/lby_data01/zhaozy/lby/PanoUAV-Track/.venvs/visual_tracking/bin/python
"$PUTRACK_PYTHON" -m unittest discover -s tests -v
"$PUTRACK_PYTHON" -m putrack.validate --frames 8 \
  --output /lby_data01/zhaozy/lby/PanoUAV-Track/results/PUTrack/my_implementation_validation
```

单元测试覆盖实际跨缝像素、逆映射、独立开关、插值差异、上下边界、重复跨 W 搜索、BFoV、
真实调用路径的 forward 计数、PSR 双向选择、空表、验证集防混用以及宏平均/区域指标。
`putrack.validate` 用真实 checkpoint 和两个 val 片段逐个检查全部 22 个预设，并对照旧
OSTrack_SSFM（开/关）及 OSTrack_LAPS，保存可视化和误差报告。它是实现验证，不是正式性能结论。
