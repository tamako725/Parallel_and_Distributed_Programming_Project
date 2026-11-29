# VGGT 1B 在 MTT S4000 与 NVIDIA A100 上的部署及精度差异分析中期报告

## 基本信息

- 课程大作业：国产计算平台上视觉与三维模型的对比与优化
- 小组：第 2 组
- 指定模型：facebook/VGGT-1B
- 国产计算平台：摩尔线程 MTT S4000
- 对照平台：NVIDIA A100
- 小组成员：[待填写]
- 成员分工：[待填写]
- 报告日期：2026 年 11 月 29 日

## 摘要

本阶段完成了 VGGT-1B 在摩尔线程 MTT S4000 和 NVIDIA A100 上的可复现部署，并在相同模型版本、相同示例输入和 FP16 autocast 设置下完成了完整预测张量的逐元素比较。两侧均成功输出相机位姿编码、深度、深度置信度、世界坐标点图和世界坐标置信度，所有元素均为有限值，输出形状完全一致。

跨平台比较表明，五类输出的余弦相似度均不低于 0.99999878，相对 L2 误差均低于 0.18%。深度和世界坐标分别有 94.65% 和 94.18% 的元素绝对误差不超过 1e-3。较明显的绝对差异主要出现在置信度输出以及世界坐标的少量局部点，但整体方向和幅值保持高度一致。当前结果支持“模型已经正确部署，国产平台输出与 A100 对照结果在数值上高度一致”的中期结论。

本文只覆盖作业步骤 1 模型部署和步骤 2 精度与结果差异分析，不讨论步骤 3 性能分析与优化。运行耗时仅作为模型成功执行的部署记录，不据此给出性能优劣结论。

## 1 实验目标与范围

本项目围绕 VGGT-1B 在国产 GPU 上的适配展开。中期阶段的目标包括：

1. 在 MTT S4000 上建立可复现的软件环境，完成真实模型权重加载和单图前向推理。
2. 在 NVIDIA A100 上使用相同源码提交、模型 revision、输入和主要精度设置完成对照部署。
3. 保存两侧完整输出张量，选择适合三维几何输出的逐元素指标，量化平台间数值差异。
4. 对观察到的差异进行解释，区分可接受的后端数值误差、输出 dtype 差异和潜在功能错误。

本阶段不包含 MTT 侧的系统性能剖析和优化实验。

## 2 模型简介

VGGT 即 Visual Geometry Grounded Transformer，是一个面向单视图或多视图场景几何预测的前馈 Transformer。输入图像首先经过 patch embedding，随后通过交替的逐帧注意力和全局注意力聚合多视图信息。共享特征连接多个任务头，可预测相机参数、深度、三维点图和点轨迹。

本实验使用单张厨房场景示例图，未提供查询点，因此轨迹头不触发。实际比较的输出包括：

| 输出名称 | 含义 | 输出形状 |
|---|---|---|
| pose_enc | 相机位姿与内参编码 | 1 × 1 × 9 |
| depth | 每像素深度 | 1 × 1 × 350 × 518 × 1 |
| depth_conf | 深度置信度 | 1 × 1 × 350 × 518 |
| world_points | 每像素世界坐标点 | 1 × 1 × 350 × 518 × 3 |
| world_points_conf | 世界坐标置信度 | 1 × 1 × 350 × 518 |

## 3 实验版本与统一设置

为减少与硬件平台无关的差异，两侧固定了同一源码和模型权重版本。

| 项目 | 固定值 |
|---|---|
| VGGT 源码提交 | a288dd0f14786c93483e45524328726ab7b1b4ce |
| Hugging Face 模型 revision | 860abec7937da0a4c03c41d3c269c366e82abdf9 |
| 模型 | facebook/VGGT-1B |
| 输入 | vggt/examples/kitchen/images/00.png |
| 推理模式 | eval 与 inference mode |
| 主要精度设置 | FP16 autocast |
| 输入输出规模 | 单图，输出分辨率 350 × 518 |

A100 侧记录的输入 SHA-256 为 54527a575988094058cdc1975b421c48e0f446726473d0ac21ea55ecb24e96a7。摩尔侧旧测量未单独记录输入哈希，但使用相同固定源码中的同一路径示例图。因此本报告将输入视为同一上游文件，同时把“摩尔侧缺少独立输入哈希”保留为证据链限制。

## 4 MTT S4000 平台部署

### 4.1 硬件与软件环境

| 项目 | 配置 |
|---|---|
| GPU | Moore Threads MTT S4000，48 GiB，架构 mp_22 |
| 操作系统 | Ubuntu 22.04.5 LTS |
| Linux Kernel | 5.15.0-105-generic |
| MUSA Runtime 与 Toolkit | 5.2.0 |
| muDNN | 3.4.0 |
| MCCL | 2.1.3 |
| Python | 3.10.22 |
| PyTorch | 2.11.0.post1 |
| torch_musa | 2.11.0.post1+b431668 |
| torchvision | 0.26.0.post1+2e3d7d6 |
| NumPy | 1.26.1 |

### 4.2 部署问题与适配

#### 4.2.1 S4000 架构 wheel 不匹配

摩尔线程公共 PyPI 中同版本 wheel 的 libmusa_kernels.so 只包含 mp_31 内核，在架构为 mp_22 的 S4000 上运行会出现 invalid device function。为保证二进制与硬件匹配，部署脚本从摩尔线程官方 S4000 镜像的构建层中提取 torch、torch_musa 和 torchvision wheels，并记录每个 wheel 的 SHA-256。该方案避免下载整张镜像，也使依赖来源和校验过程可复现。

#### 4.2.2 单卡 MCCL 导入兼容

宿主机 MCCL 2.1.3 缺少 torch_musa 导入阶段引用的若干较新分布式符号。本实验仅执行单卡推理，不调用 MCCL 通信功能，因此使用 mccl_single_gpu_compat.c 补齐动态加载符号，并让桩函数在被调用时显式返回错误。该兼容库只适用于本次单卡推理，不能用于多卡或分布式任务。

#### 4.2.3 小型坐标张量 CPU 回退

当前 S4000 软件栈缺少部分 torch.arange 和 torch.linspace 的设备内核。VGGT 在旋转位置编码和 UV 网格生成中使用这些算子。适配补丁将小型、确定性的坐标元数据先在 CPU 生成，再复制到 MUSA 设备，涉及 PositionGetter、RotaryPositionEmbedding2D 和 create_uv_grid 等位置。该改动不改变模型权重和几何公式，只替换元数据张量的生成位置。

### 4.3 部署验证

MTT S4000 已完成真实 VGGT-1B 权重加载和单图前向。FP16 测量摘要记录模型加载约 11.13 秒、单次前向约 10.84 秒、峰值显存约 5185.66 MiB。五类输出均生成成功且全部为有限值。预测文件 SHA-256 为 0140e878925785bc4dc272d3435329d39afeb987824ad0e66f228fb7b833b5d4。

上述时间仅用于证明模型完成运行，不属于本报告的性能比较。

## 5 NVIDIA A100 平台部署

### 5.1 硬件与软件环境

| 项目 | 配置 |
|---|---|
| GPU | NVIDIA A100-SXM4-40GB |
| 服务器 GPU 数量 | 8 |
| NVIDIA Driver | 580.95.05 |
| 操作系统 | Ubuntu 22.04.5 LTS |
| Linux Kernel | 5.15.0-181-generic |
| Python | 3.10.12 |
| PyTorch | 2.3.1+cu121 |
| torchvision | 0.18.1+cu121 |
| CUDA Runtime | 12.1 |
| cuDNN | 8.9.2.26 |
| NumPy | 1.26.4 |

### 5.2 环境与权重安装

A100 使用独立账号和用户目录完成部署，不依赖 sudo。setup_a100.sh 使用 uv 创建 env-a100 环境，检出固定 VGGT 源码提交并安装锁定依赖。由于服务器不能直连 huggingface.co，权重下载脚本从 ModelScope 获取与官方 revision 对应的文件，使用 16 路 HTTP Range 下载，并在组装后对 5,026,367,224 字节的 model.safetensors 重新计算 SHA-256。

权重最终 SHA-256 为 f164acf60724910d8fe1578bb499d800850c7bb0948db7555c413f9fbe60467e。校验不通过时脚本不会将文件安装到 Hugging Face 缓存。

### 5.3 运行设置与验证

运行前通过 nvidia-smi 选择空闲 GPU，本次使用物理 GPU 7。进程内该设备映射为 cuda:0。A100 显式关闭 TF32，使用 FP16 autocast，并在计时前后调用 torch.cuda.synchronize。

部署记录显示模型加载约 65.11 秒，首次前向约 6.68 秒，峰值显存约 6978.74 MiB。五类输出均生成成功且全部为有限值。预测文件 SHA-256 为 06d230b7442d914e7cf2ffef05f79d15c1b67e76c66adcbd0a31379d59a0f42c。

本报告不使用这些数据评价 A100 与 MTT S4000 的性能差异。

## 6 精度与结果差异分析方法

### 6.1 比较对象

主比较选择 MTT S4000 FP16 autocast 预测作为 reference，A100 FP16 autocast 预测作为 candidate。比较前验证：

- 两个文件均为包含五个输出的字典；
- 输出键集合完全一致；
- 每个对应张量形状完全一致；
- 两侧张量均不包含 NaN 或无穷值；
- 比较时统一转换为 CPU float64，以避免指标计算过程引入额外精度损失。

### 6.2 指标

对 reference 张量 x 和 candidate 张量 y，计算以下指标：

- 平均绝对误差：MAE = mean(|y - x|)
- 均方根误差：RMSE = sqrt(mean((y - x)^2))
- 最大绝对误差：max(|y - x|)
- 相对 L2 误差：||y - x||2 / ||x||2
- 余弦相似度：(x · y) / (||x||2 ||y||2)
- 绝对误差不超过 1e-4、1e-3 和 1e-2 的元素比例
- 绝对误差的 P50、P95 和 P99 分位数

这些指标同时反映平均偏差、局部最坏误差、整体相对偏差和输出方向一致性。对于尺度不同的深度、坐标和置信度输出，相对 L2 误差和余弦相似度比单独使用最大误差更适合判断整体一致性。

## 7 精度比较结果

| 输出 | 元素数 | MAE | RMSE | 最大绝对误差 | 相对 L2 误差 | 余弦相似度 | 误差 ≤ 1e-3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| pose_enc | 9 | 3.3772e-05 | 8.4511e-05 | 2.5254e-04 | 1.6615e-04 | 0.999999989 | 100.00% |
| depth | 181300 | 2.7838e-04 | 4.8206e-04 | 1.2642e-02 | 3.8418e-04 | 0.999999945 | 94.65% |
| depth_conf | 181300 | 3.6845e-03 | 7.4963e-03 | 1.7536e-01 | 1.4732e-03 | 0.999999029 | 43.31% |
| world_points | 543900 | 3.4116e-04 | 1.2277e-03 | 9.2745e-02 | 1.5953e-03 | 0.999998784 | 94.18% |
| world_points_conf | 181300 | 7.4764e-03 | 1.1462e-02 | 1.6218e-01 | 1.7661e-03 | 0.999999485 | 36.93% |

### 7.1 相机位姿编码

pose_enc 只有 9 个元素。MTT 侧保存为 FP16，A100 侧保存为 FP32，但 MAE 仅为 3.38e-5，全部元素绝对误差均小于 1e-3，余弦相似度接近 1。该结果说明存储 dtype 不同没有造成显著位姿编码偏差。

### 7.2 深度输出

depth 的相对 L2 误差为 0.0384%，余弦相似度为 0.999999945，94.65% 的像素绝对误差不超过 1e-3。最大绝对误差为 0.01264，但只出现在少量局部位置，整体深度结构高度一致。

### 7.3 世界坐标点图

world_points 包含 543900 个元素，是本次规模最大的输出。其相对 L2 误差为 0.1595%，余弦相似度为 0.999998784，94.18% 的元素绝对误差不超过 1e-3。虽然局部最大绝对误差为 0.09275，但平均绝对误差只有 3.41e-4，说明差异集中于少数位置，没有形成整体坐标漂移。

### 7.4 置信度输出

depth_conf 和 world_points_conf 的 MAE 分别为 0.00368 和 0.00748，绝对误差小于 1e-3 的比例低于几何主输出。置信度数值本身范围更大，并且可能对后端舍入和中间激活差异更敏感。尽管如此，两类置信度的相对 L2 误差仍低于 0.18%，余弦相似度均超过 0.999999，整体排序和空间分布保持一致。

## 8 差异来源分析

### 8.1 输出头 autocast 行为

A100 的 pose_enc 为 FP32，而 MTT S4000 的 pose_enc 为 FP16；其余四类输出两侧均为 FP32。VGGT 部分输出头使用 torch.cuda.amp.autocast(enabled=False) 控制 CUDA 精度，但该上下文不能等价控制 MUSA。平台相关 autocast 语义是 pose_enc dtype 不同的直接原因。逐元素比较前统一转换到 float64，可以把 dtype 差异与数值差异分开处理。

### 8.2 后端与软件栈差异

两侧分别使用 MUSA 和 CUDA 后端，PyTorch 版本也不同。卷积、注意力、归一化和插值等算子的具体 kernel、累加顺序及舍入行为可能不同。深度网络会逐层传播这些微小差异，因此最终输出不应要求逐位相同。

### 8.3 MTT 兼容回退

MTT 适配将小型坐标张量的 arange 和 linspace 移到 CPU 生成后再复制到设备。坐标定义、dtype 和后续公式保持不变，因此该回退不应产生系统性几何偏差。当前高余弦相似度和低相对 L2 误差支持这一判断。

### 8.4 是否需要进一步定位算子

本次没有观察到输出形状错误、非有限值、整体符号翻转、尺度漂移或明显结构失真。所有输出的相对 L2 误差低于 0.18%，因此中期阶段没有证据表明存在需要修复的大幅计算偏差。若后续要求进一步压缩误差，可通过模块级 hook 保存中间特征，按 patch embedding、交替注意力块和各输出头逐层定位误差增长位置。

## 9 可复现性与代码材料

仓库 main 分支包含：

- 两侧运行环境说明；
- MTT S4000 与 A100 的环境搭建脚本；
- 两侧运行脚本；
- MTT 兼容补丁和单卡 MCCL 兼容代码；
- 固定依赖列表；
- 两侧可提交的结果摘要；
- 通用逐元素比较脚本；
- JSON 和 CSV 格式的完整比较指标。

完整模型权重、虚拟环境和 predictions.pt 不提交 Git。比较所需的完整张量保留在实验服务器，并由 .gitignore 排除。

跨平台比较可通过以下命令复现：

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

## 10 中期结论

1. VGGT-1B 已在 MTT S4000 上完成真实权重部署和单图推理。针对 mp_22 wheel、MCCL 导入符号和设备端坐标生成算子缺失的问题，已经形成可复现的适配方案。
2. VGGT-1B 已在 A100 上按相同源码提交、模型 revision、输入路径和 FP16 autocast 设置完成对照部署。
3. 两侧五类输出的键、形状和有限性完全一致。余弦相似度均不低于 0.99999878，相对 L2 误差均低于 0.18%，没有发现需要立即修复的大幅计算偏差。
4. pose_enc 的存储 dtype 差异来自 CUDA 专用 autocast 控制在 MUSA 后端上的语义差异；统一 dtype 后其数值误差很小。
5. 当前材料满足中期阶段对“模型部署”和“精度与结果差异分析”的要求。正式提交前仍需补充小组成员姓名和具体分工，并建议在摩尔侧补录输入文件 SHA-256，以完善证据链。

## 附录 A 自检结果

| 检查项 | 结果 |
|---|---|
| 两侧环境说明与锁定版本 | 通过 |
| 两侧部署和运行脚本语法 | 通过 |
| A100 环境可用性 | 通过，CUDA 可用并识别 8 张 GPU |
| 模型与源码 revision | 通过 |
| 五类输出键、形状与有限性 | 通过 |
| 两侧预测文件 SHA-256 | 通过 |
| 比较 JSON 与 CSV 重新生成 | 通过 |
| 比较脚本 Python 语法 | 通过 |
| main 与 origin/main 一致性 | 通过 |
| Git 中无模型权重、预测张量、私钥或 token | 通过 |
| 步骤 3 性能分析与优化 | 本报告不检查 |

## 附录 B 主要文件

- deployment/ENVIRONMENT.md
- deployment/ENVIRONMENT_A100.md
- deployment/setup_s4000.sh
- deployment/setup_a100.sh
- deployment/run_vggt_musa.py
- deployment/run_vggt_a100.py
- deployment/vggt_musa_cpu_grid_fallback.patch
- deployment/compare_predictions.py
- deployment/results/summary.json
- deployment/results/a100-summary.json
- comparison/README.md
- comparison/results/mtt-s4000-vs-a100-fp16.json
- comparison/results/mtt-s4000-vs-a100-fp16.csv
