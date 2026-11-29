# VGGT-1B：MTT S4000 与 NVIDIA A100 对比

本目录给出相同 VGGT-1B 任务在摩尔线程 MTT S4000 与 NVIDIA A100 上的逐元素输出差异和运行性能对照。主比较使用两侧的 FP16 autocast 推理结果。

## 对比条件

| 项目 | MTT S4000 | NVIDIA A100 |
|---|---|---|
| 模型 | facebook/VGGT-1B | facebook/VGGT-1B |
| 模型 revision | 固定部署版本 | 860abec7937da0a4c03c41d3c269c366e82abdf9 |
| 输入 | vggt/examples/kitchen/images/00.png | 同一上游示例文件 |
| 运行精度 | FP16 autocast | FP16 autocast |
| 后端 | MUSA | CUDA 12.1 |
| PyTorch | 2.11.0.post1 | 2.3.1+cu121 |

A100 记录的输入 SHA-256 为 54527a575988094058cdc1975b421c48e0f446726473d0ac21ea55ecb24e96a7。摩尔侧旧测量没有记录输入哈希，因此两侧字节一致性依据相同的上游示例路径和固定部署版本，而非两份独立哈希证明。

预测文件 SHA-256：

- MTT S4000 FP16：0140e878925785bc4dc272d3435329d39afeb987824ad0e66f228fb7b833b5d4
- NVIDIA A100 FP16：06d230b7442d914e7cf2ffef05f79d15c1b67e76c66adcbd0a31379d59a0f42c

## 逐元素精度结果

误差按 A100 - MTT S4000 计算。所有输出的键、形状和有限性检查均通过。

| 输出 | 元素数 | MAE | RMSE | 最大绝对误差 | 相对 L2 误差 | 余弦相似度 | 绝对误差 ≤ 1e-3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| pose_enc | 9 | 3.3772e-05 | 8.4511e-05 | 2.5254e-04 | 1.6615e-04 | 0.999999989 | 100.00% |
| depth | 181,300 | 2.7838e-04 | 4.8206e-04 | 1.2642e-02 | 3.8418e-04 | 0.999999945 | 94.65% |
| depth_conf | 181,300 | 3.6845e-03 | 7.4963e-03 | 1.7536e-01 | 1.4732e-03 | 0.999999029 | 43.31% |
| world_points | 543,900 | 3.4116e-04 | 1.2277e-03 | 9.2745e-02 | 1.5953e-03 | 0.999998784 | 94.18% |
| world_points_conf | 181,300 | 7.4764e-03 | 1.1462e-02 | 1.6218e-01 | 1.7661e-03 | 0.999999485 | 36.93% |

完整数值见 results/mtt-s4000-vs-a100-fp16.json 和对应 CSV。

### 结果解释

- 五类输出余弦相似度均不低于 0.99999878，相对 L2 误差均低于 0.18%，整体几何结果高度一致。
- 深度和世界坐标分别有 94.65% 与 94.18% 的元素绝对误差不超过 1e-3。
- 较大绝对误差主要出现在置信度输出和世界坐标少数局部点，但其相对 L2 误差仍约为 0.15%–0.18%。
- MTT 的 pose_enc 保存为 FP16，A100 保存为 FP32；其余四类输出两侧均为 FP32。这与 VGGT 输出头中 CUDA 专用 autocast 控制在 MUSA 后端上的行为差异相符。
- 这些指标衡量跨后端数值一致性，不是相对于真实场景标注的任务精度。

## 性能结果

| 指标 | MTT S4000 | NVIDIA A100 |
|---|---:|---:|
| 单次记录前向 | 10.8431 s | 冷启动 6.6790 s |
| 稳态前向 | 未按相同方法测量 | 0.10694 s（3 次预热、10 次统计） |
| 峰值显存 | 5185.66 MiB | 6978.74 MiB |

MTT 的 10.8431 秒来自一次部署运行，A100 的 0.10694 秒来自预热后的重复统计，口径不同，不能把约 101 倍直接解释为严格硬件加速比。以单次记录和 A100 冷启动粗略比较，A100 用时约为 MTT 的 61.6%（约 1.62 倍快），但仍包含不同后端初始化及软件栈影响。正式性能结论需要在 MTT 上补做相同预热、同步和重复次数。

A100 峰值显存约高 34.6%，可能受 PyTorch 版本、内存分配器、输出类型及后端工作区差异共同影响。

## 复现比较

完整预测张量由根目录的 *.pt 规则排除，不提交 Git。在 A100 服务器已有两侧预测文件时运行：

~~~bash
cd /home/group2/Parallel_and_Distributed_Programming_Project
./env-a100/bin/python deployment/compare_predictions.py \
  --reference measure/outputs/precision-fp16/predictions.pt \
  --candidate outputs/a100-deployment/predictions.pt \
  --reference-label "MTT S4000 FP16 autocast" \
  --candidate-label "NVIDIA A100 FP16 autocast" \
  --json-output comparison/results/mtt-s4000-vs-a100-fp16.json \
  --csv-output comparison/results/mtt-s4000-vs-a100-fp16.csv
~~~

摩尔侧 FP16 重复运行逐元素一致；FP16 与 FP32 的详细比较位于 measure/outputs/precision-comparison/。
