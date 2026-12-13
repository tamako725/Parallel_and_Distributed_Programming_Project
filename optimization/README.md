# VGGT-1B 在 MTT S4000 上的推理优化

实验日期：2026-12-13（Asia/Shanghai）

## 结论

在 MTT S4000 48 GiB 上，针对 VGGT-1B 的等价推理优化已经形成完整实验闭环。最终采用三项改动：

1. 创建特殊位置张量时直接指定 MUSA 设备和 dtype，减少不必要的张量搬运。
2. RoPE 直接使用 token 序列长度确定频率表范围，消除 `positions.max()` 引起的设备到主机同步。
3. 对 DPT 位置编码使用最多 16 项的多尺寸缓存。VGGT 的 DPT head 在一次前向中会访问多个空间尺寸，因此只缓存“最后一个尺寸”会在下一轮被逐项顶掉；有限容量的多尺寸缓存既能命中，又避免无界增长。

在统一的 1/2/4/8 视图协议下，FP16 中位延迟分别下降 **20.07%、13.93%、8.85%、5.05%**。8 视图原版和优化版的五类输出逐张量比较，最大绝对误差和 MAE 均为 **0**。

## 环境与协议

- GPU：MTT S4000 48 GiB
- PyTorch / torch_musa：2.11.0.post1
- VGGT：`facebookresearch/vggt@a288dd0f14786c93483e45524328726ab7b1b4ce`
- 权重：`facebook/VGGT-1B@860abec7937da0a4c03c41d3c269c366e82abdf9`
- 输入：VGGT kitchen 示例的 `00.png` 至 `07.png`
- 精度：MUSA FP16 autocast
- 规模：1、2、4、8 视图
- 每个规模：3 次重复；每次 5 次预热、20 次计时
- 计时：每次前后执行 `torch.musa.synchronize()`
- 顺序：三轮分别使用正序、逆序和轮换顺序，降低热状态与顺序偏差
- 报告指标：全部样本中位数、P90、吞吐、峰值显存，以及三次重复中位数的 CV

## 多视图结果

| 视图数 | 原版中位延迟 | 优化中位延迟 | 延迟下降 | 加速比 | 原版吞吐 | 优化吞吐 | 峰值显存变化 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.244992 s | 0.195813 s | 20.07% | 1.251× | 4.0818 views/s | 5.1069 views/s | +105.6 MiB |
| 2 | 0.346614 s | 0.298340 s | 13.93% | 1.162× | 5.7701 views/s | 6.7038 views/s | +140.4 MiB |
| 4 | 0.528635 s | 0.481854 s | 8.85% | 1.097× | 7.5667 views/s | 8.3013 views/s | +195.9 MiB |
| 8 | 0.916234 s | 0.869948 s | 5.05% | 1.053× | 8.7314 views/s | 9.1959 views/s | +194.8 MiB |

优化收益随视图数增加而减小，原因是被消除的同步和位置编码构造主要是固定或弱随视图数增长的开销，而 Transformer 与 dense head 的主体计算随视图数增长。即便如此，优化在四个规模上都保持正收益。优化后的峰值显存从 1 视图约 5.19 GiB 增至 8 视图约 7.03 GiB，远低于 48 GiB 容量。

三次重复的中位数 CV 均很低：优化组在 1/2/4/8 视图下分别约为 0.04%、0.01%、0.01%、0.02%，说明结果稳定。精确值以汇总 JSON/CSV 为准。

## 数值等价性

另行对 8 张真实图片各执行一次原版和优化版完整前向，并使用 `compare_predictions.py` 对以下输出逐元素比较：

- `pose_enc`
- `depth`
- `depth_conf`
- `world_points`
- `world_points_conf`

五类输出形状、dtype 均一致；所有输出的最大绝对误差、MAE、RMSE、相对 L2 误差均为 0。临时预测张量在比较完成后已删除，比较指标和临时预测文件的 SHA-256 保存在结果 JSON/CSV 中。

## 未采用的尝试

- **MUSA Graph**：可以完成捕获与回放，但在当前工作负载上回放中位延迟约 0.198932 s，高于对应 eager 的 0.195615 s，慢约 1.75%，且首次捕获约需 1.276 s，因此不纳入最终方案。
- **跳过 point head**：延迟可下降约 10.85%，但会删除 world points 与对应置信度，属于功能裁剪而非等价优化，因此不纳入最终方案。
- **只缓存最后一种位置编码尺寸**：因 DPT 多尺度访问导致缓存抖动，实际没有稳定命中；已替换为有界多尺寸缓存。

## 复现

当前源码已应用优化补丁。运行优化版多视图基准：

```bash
cd /root/Parallel_and_Distributed_Programming_Project
. deployment/env_musa.sh
python deployment/benchmark_vggt_multiview.py \
  /root/autodl-tmp/vggt-group2/vggt/examples/kitchen/images/{00..07}.png \
  --label optimized-bounded-cache \
  --views 1 2 4 8 --repeats 3 --warmup 5 --iterations 20 \
  --dtype fp16 \
  --output optimization/results/mtt-s4000-multiview-optimized-fp16.json
```

原版数据是在反向应用优化补丁后按相同协议测得，并在进程退出钩子中恢复补丁。补丁可逆性已通过 `patch -R --dry-run` 检查。

## 产物

- `deployment/vggt_musa_inference_optimization.patch`：最终可逆优化补丁
- `deployment/benchmark_vggt_musa.py`：单视图计时与 profiler 脚本
- `deployment/benchmark_vggt_multiview.py`：多视图重复实验脚本
- `deployment/benchmark_musa_graph.py`：MUSA Graph 对照实验脚本
- `optimization/results/mtt-s4000-multiview-original-fp16.json`：原版原始样本
- `optimization/results/mtt-s4000-multiview-optimized-fp16.json`：最终优化版原始样本
- `optimization/results/multiview-original-vs-optimized.json`：成对汇总
- `optimization/results/multiview-original-vs-optimized.csv`：成对表格
- `optimization/results/multiview-8-output-equivalence.json`：8 视图逐张量等价性
- `optimization/results/multiview-8-output-equivalence.csv`：等价性表格
