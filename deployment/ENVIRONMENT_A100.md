# 第 2 组：VGGT-1B 在 NVIDIA A100 上的运行环境

记录日期：2026-11-29（Asia/Shanghai）

## 任务定位

A100 作为摩尔线程 MTT S4000 的对照平台。两侧使用相同的 VGGT 源码提交、模型 revision、示例输入与 FP16 autocast。A100 侧完成可复现部署、真实前向和稳态延迟测量。

## 硬件与系统

- GPU：NVIDIA A100-SXM4-40GB，单卡 40960 MiB
- GPU 数量：8（共享服务器；运行前应重新选择空闲卡）
- NVIDIA Driver：580.95.05
- CPU：AMD EPYC 7742，双路，256 个逻辑 CPU（1 个逻辑 CPU 离线）
- CPU 架构：x86_64
- 操作系统：Ubuntu 22.04.5 LTS
- Kernel：5.15.0-181-generic

## Python 与模型栈

- Python：3.10.12
- uv：0.13.10
- PyTorch：2.3.1+cu121
- torchvision：0.18.1+cu121
- CUDA Runtime：12.1
- cuDNN：8.9.2.26
- NumPy：1.26.4
- Pillow：12.3.0
- huggingface_hub：2.5.0
- einops：0.8.2
- safetensors：0.8.0
- VGGT 源码：`facebookresearch/vggt@a288dd0f14786c93483e45524328726ab7b1b4ce`
- 模型：`facebook/VGGT-1B`
- Hugging Face revision：`860abec7937da0a4c03c41d3c269c366e82abdf9`
- `model.safetensors` SHA-256：`f164acf60724910d8fe1578bb499d800850c7bb0948db7555c413f9fbe60467e`

完整依赖见 `requirements-a100-lock.txt`。

## 路径

所有环境、源码、模型缓存和结果均留在 A100 服务器：

- 仓库：`/home/group2/Parallel_and_Distributed_Programming_Project`
- Python 环境：`env-a100`
- VGGT 源码：`vggt`
- Hugging Face 缓存：`hf-cache`
- 运行输出：`outputs/a100-deployment`

以上大文件目录均已被 `.gitignore` 排除。

## 从空环境部署

在仓库根目录执行：

```bash
./deployment/setup_a100.sh
```

脚本会：

1. 在用户目录安装 uv（不需要 sudo）；
2. 检出固定的 VGGT 源码提交；
3. 创建 `env-a100` 并安装 CUDA 12.1 版 PyTorch；
4. 从 ModelScope 下载与 Hugging Face revision 完全相同的权重；
5. 对 5,026,367,224 字节的权重执行 SHA-256 校验后写入 Hugging Face 缓存。

由于服务器不能直连 `huggingface.co`，`download_vggt_weights.sh` 使用 16 路 HTTP Range 下载。ModelScope 返回的 `X-Linked-Etag` 与官方权重 SHA-256 一致，脚本仍会在组装后重新计算完整 SHA-256，校验失败不会安装。

## 运行与测量

先用 `nvidia-smi` 选择空闲物理 GPU。以下示例选择物理 GPU 7；进程内它显示为 `cuda:0`：

```bash
cd /home/group2/Parallel_and_Distributed_Programming_Project
HF_HOME="$PWD/hf-cache" \
HF_HUB_OFFLINE=1 \
CUDA_VISIBLE_DEVICES=7 \
env-a100/bin/python deployment/run_vggt_a100.py \
  vggt/examples/kitchen/images/00.png \
  --output-dir outputs/a100-deployment \
  --warmup-runs 3 \
  --benchmark-runs 10
```

计时前后均调用 `torch.cuda.synchronize()`。脚本先记录一次冷前向，再预热 3 次，最后统计 10 次稳态前向；模型加载时间不计入稳态推理延迟。TF32 显式关闭，外层使用 FP16 autocast。

## 已验证结果

输入：`vggt/examples/kitchen/images/00.png`

- 输入 SHA-256：`54527a575988094058cdc1975b421c48e0f446726473d0ac21ea55ecb24e96a7`
- 设备：NVIDIA A100-SXM4-40GB
- 模型加载：65.113 s（不计入推理延迟）
- 首次前向：6.679 s（包含首次 CUDA kernel/JIT 等开销）
- 稳态前向均值：0.106941 s
- 稳态前向中位数：0.105631 s
- 稳态最小/最大：0.105224 / 0.112869 s
- 稳态标准差：0.002628 s
- 峰值显存：6978.74 MiB
- 输出：`pose_enc`、`depth`、`depth_conf`、`world_points`、`world_points_conf`
- 所有输出均为有限值
- `predictions.pt` SHA-256：`06d230b7442d914e7cf2ffef05f79d15c1b67e76c66adcbd0a31379d59a0f42c`
- `summary.json` SHA-256：`8ff44756ab021a72e37884d49f82d18408379f993f37c4f37d7839fb37c4d661`

可提交的摘要复制在 `deployment/results/a100-summary.json`；完整张量保留在远端并由 Git 忽略。

## 与摩尔侧部署摘要的初步一致性

两侧输出形状一致且全部为有限值。仅按摘要中的全局均值比较：

| 输出 | MTT S4000 均值 | A100 均值 | 绝对差 |
|---|---:|---:|---:|
| pose_enc | 0.2895510495 | 0.2895208597 | 0.0000301898 |
| depth | 1.1666910648 | 1.1668740511 | 0.0001829863 |
| depth_conf | 4.1637825966 | 4.1657509804 | 0.0019683838 |
| world_points | 0.3596034050 | 0.3596407175 | 0.0000373125 |
| world_points_conf | 5.2327437401 | 5.2395510674 | 0.0068073273 |

这只是部署级摘要核对，不等同于逐元素精度评价。仓库没有提交摩尔侧 `predictions.pt`，因此逐元素 MAE、RMSE、最大误差等应在取得摩尔侧完整张量后另行计算。

摩尔侧记录的 11.018 s 是单次部署前向，不是预热后的性能基准，因此不应直接与 A100 的 0.106941 s 稳态均值计算加速比。

### 输出 dtype 说明

A100 的 `pose_enc` 为 FP32，而摩尔侧摘要记录为 FP16；其余四类输出两侧均为 FP32。VGGT 源码在相机、深度和点图头外使用 `torch.cuda.amp.autocast(enabled=False)`，该上下文只控制 CUDA，不能等价控制 MUSA，因此这是需要在后续精度分析中单独记录的平台行为差异。进行逐元素比较时应先统一转换为 FP32，不能以序列化文件是否逐位相同作为一致性标准。

## 后续精度对比更新

现已取得摩尔侧完整 FP16 预测张量，并在 A100 服务器上完成逐元素比较。比较脚本为 deployment/compare_predictions.py，完整指标位于 comparison/results/mtt-s4000-vs-a100-fp16.json 和对应 CSV；分析结论见 comparison/README.md。此前“只能比较摘要均值”的说明仅记录 A100 初始部署时的状态。
