# 语言跟踪模型

| 模型 | 官方源码 | 推理配置 | 输入 |
|---|---|---|---|
| JointNLT | https://github.com/lizhou-cs/JointNLT | `swin_b_ep300` / `JOINT` | RGB 帧 + 目标文本 |
| MVLM | https://github.com/inha-vllab/MVLM | `mvlm_TF` | RGB 帧 + 目标文本 |

恢复的官方源码保留独立 Git 历史。MVLM 稀疏检出 `lib`、`experiments`、`tracking`，省略演示视频与图片。
最终跟踪器权重位于 `checkpoints_pretrained/<模型>/`；BERT/CLIP 等构建依赖位于 `checkpoints/<模型>/`。

在 `data/final_V2` 的完整 test 集上运行零样本语言跟踪：

```bash
MODEL=JointNLT GPU_IDS=0,1,2,3 bash scripts/run_language_zero_shot.sh
MODEL=MVLM GPU_IDS=4,5,6,7 bash scripts/run_language_zero_shot.sh
```

结果分别写入 `results/zero-shot/JointNLT` 和 `results/zero-shot/MVLM`。
适配层不接收初始化真值框。JointNLT 的原生接口仍要求一个不会用于 JOINT 推理的 annotation 参数，适配层提供固定占位值。
MVLM 的 template-free 编码器忽略模板；适配层使用整幅图像范围作为占位框，并在首帧执行原生全局定位，首帧评分使用该预测。
模型结构、权重和后续跟踪算法均沿用官方实现。
