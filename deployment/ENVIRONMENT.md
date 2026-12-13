# 第 2 组：VGGT-1B 在 MTT S4000 上的运行环境

记录日期：2026-11-14（Asia/Shanghai）

## 硬件与系统

- GPU：Moore Threads MTT S4000，48 GiB（`49152 MiB`），计算架构 `mp_22`
- CPU 架构：x86_64
- 操作系统：Ubuntu 22.04.5 LTS
- Kernel：5.15.0-105-generic
- `mthreads-gmi`：2.4.2
- Linux Driver：5.2.0-server
- MUSA Runtime / Toolkit / MCC：5.2.0
- muDNN：3.4.0
- MCCL：2.1.3，build arch 22

## Python 与模型栈

- Python：3.10.22
- PyTorch：2.11.0.post1
- torch_musa：2.11.0.post1+b431668
- torchvision：0.26.0.post1+2e3d7d6
- NumPy：1.26.1
- Pillow：12.3.0
- huggingface_hub：2.4.0
- einops：0.8.2
- safetensors：0.8.0
- VGGT 源码：`facebookresearch/vggt@a288dd0f14786c93483e45524328726ab7b1b4ce`
- 模型：`facebook/VGGT-1B`
- Hugging Face revision：`860abec7937da0a4c03c41d3c269c366e82abdf9`

完整 Python 依赖见 `requirements-lock.txt`。

## 模型结构简述

VGGT（Visual Geometry Grounded Transformer）是面向单视图或多视图场景几何预测的前馈 Transformer。输入图像先经过 patch embedding，随后由交替的逐帧注意力和全局注意力聚合多视图特征；在共享特征之上，模型包含相机参数头、深度头、三维点图头和点轨迹头。本次部署验证未提供查询点，因此实际输出相机编码、深度及其置信度、世界坐标点图及其置信度；轨迹头未触发。

## S4000 wheel 来源与校验

摩尔线程公共 PyPI 中同版本 wheel 的 `libmusa_kernels.so` 仅含 `mp_31`，在 S4000（`mp_22`）上会导致 `invalid device function`。本部署从摩尔线程官方 S4000 镜像
`registry.mthreads.com/mcconline/inference/vllm:v0.31.0-amd64-qy-musa5.2.0`
的构建层提取实际编译的 wheels：

| wheel | SHA-256 |
|---|---|
| `torch-2.11.0.post1-cp310-cp310-linux_x86_64.whl` | `35b589046dcdc2ffb4a191fe1e81d144a9c36cd47f3dd8a9265f790fb4d01706` |
| `torch_musa-2.11.0.post1-cp310-cp310-linux_x86_64.whl` | `f654e5a32be32b00e246a7905bea4aae3509cac1dd9d62928a1698bf2ec45991` |
| `torchvision-0.26.0.post1+2e3d7d6-cp310-cp310-linux_x86_64.whl` | `76d4f7568ceb309c56ca5775048fbdfa448455f2f7c48ca615f27714d99a05b3` |

`extract_s4000_wheels.py` 只下载官方镜像中构建 torch、torch_musa、torchvision 的三层，而非下载整张镜像。

## 路径与磁盘

所有大文件均位于数据盘：

- 根目录：`/root/autodl-tmp/vggt-group2`
- Conda 环境：`/root/autodl-tmp/vggt-group2/env211`
- VGGT 源码：`/root/autodl-tmp/vggt-group2/vggt`
- Hugging Face 缓存：`/root/autodl-tmp/vggt-group2/hf-cache`
- 官方 wheels：`/root/autodl-tmp/vggt-group2/s4000-wheels`
- 输出：`/root/autodl-tmp/vggt-group2/outputs`

完成验证时，数据盘使用约 12 GiB、剩余约 39 GiB；系统盘使用约 397 MiB。

## 单卡 MCCL 兼容说明

宿主镜像的 MCCL 2.1.3 缺少 torch_musa 导入时引用的若干新分布式符号。本任务为单卡 VGGT 推理，不调用 MCCL，因此 `mccl_single_gpu_compat.c` 仅补齐动态加载符号，并让所有桩函数显式返回错误。它不得用于多卡或分布式任务。

## 已验证结果

输入：VGGT 仓库示例图 `examples/kitchen/images/00.png`。

- 设备：`musa:0` / MTT S4000
- 推理 dtype：FP16 autocast
- 模型加载：16.294 s（仅作部署记录，不作为性能测试）
- 单图前向：11.018 s（仅作部署记录，不作为性能测试）
- 峰值显存：5185.66 MiB
- 输出：`pose_enc`、`depth`、`depth_conf`、`world_points`、`world_points_conf`
- 所有输出均为有限值
- `predictions.pt` SHA-256：`0140e878925785bc4dc272d3435329d39afeb987824ad0e66f228fb7b833b5d4`
- `summary.json` SHA-256：`04b7bede8c9bc02939df6ec638f8ae0226daf7d23b459408e27b65cb3904b801`

第 1 步部署、第 2 步 A100 精度对比和第 3 步 S4000 性能优化均已完成；跨平台结果见 `../comparison/README.md`，优化与复现细节见 `../optimization/README.md`。
