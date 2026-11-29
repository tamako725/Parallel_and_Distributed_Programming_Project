# VGGT-1B：MTT S4000 与 NVIDIA A100 部署及对比

本仓库保存第 2 组 facebook/VGGT-1B 在摩尔线程 MTT S4000 和 NVIDIA A100 上的部署、运行证据与跨平台逐元素对比。

- main：两侧部署、测量摘要和最终对比结果
- a100：A100 部署阶段的历史分支

模型权重、虚拟环境、上游源码检出和完整预测张量不提交 Git。

## 核心结果

相同示例输入和 FP16 autocast 设置下，五类输出的余弦相似度均不低于 0.99999878，相对 L2 误差均低于 0.18%。深度与世界坐标分别有 94.65% 和 94.18% 的元素绝对误差不超过 1e-3。

A100 稳态单图前向均值为 0.106941 s（3 次预热、10 次统计），峰值显存为 6978.74 MiB。MTT S4000 的现有记录为单次前向 10.8431 s、峰值显存 5185.66 MiB；由于两侧计时方法不同，不直接声明稳态加速比。

完整分析见：

- comparison/README.md
- comparison/results/mtt-s4000-vs-a100-fp16.json
- comparison/results/mtt-s4000-vs-a100-fp16.csv

## A100 侧快速复现

~~~bash
cd /home/group2/Parallel_and_Distributed_Programming_Project
./deployment/setup_a100.sh
nvidia-smi
~~~

选择空闲 GPU 后运行；下面以物理 GPU 7 为例：

~~~bash
HF_HOME="$PWD/hf-cache" \
HF_HUB_OFFLINE=1 \
CUDA_VISIBLE_DEVICES=7 \
env-a100/bin/python deployment/run_vggt_a100.py \
  vggt/examples/kitchen/images/00.png \
  --output-dir outputs/a100-deployment \
  --warmup-runs 3 \
  --benchmark-runs 10
~~~

A100 侧材料：

- deployment/ENVIRONMENT_A100.md
- deployment/requirements-a100-lock.txt
- deployment/results/a100-summary.json
- deployment/run_vggt_a100.py
- deployment/setup_a100.sh

## 摩尔线程侧复现

摩尔侧部署材料：

- deployment/ENVIRONMENT.md
- deployment/setup_s4000.sh
- deployment/run_vggt_musa.py
- deployment/requirements-lock.txt
- deployment/results/summary.json

原服务器上的复现命令：

~~~bash
cd /root/autodl-tmp/vggt-group2
. ./env_musa.sh
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_OFFLINE=1
python run_vggt_musa.py \
  vggt/examples/kitchen/images/00.png \
  --output-dir outputs/deployment-smoke
~~~

摩尔侧补充测量摘要位于 measure/。完整 .pt 预测文件保留在实验服务器，不跟踪到 Git。

## 重新生成跨平台比较

~~~bash
./env-a100/bin/python deployment/compare_predictions.py \
  --reference measure/outputs/precision-fp16/predictions.pt \
  --candidate outputs/a100-deployment/predictions.pt \
  --reference-label "MTT S4000 FP16 autocast" \
  --candidate-label "NVIDIA A100 FP16 autocast" \
  --json-output comparison/results/mtt-s4000-vs-a100-fp16.json \
  --csv-output comparison/results/mtt-s4000-vs-a100-fp16.csv
~~~

连接凭据、VPN 信息和 GitHub token 不在仓库中，也不应提交。

## 中期报告

- reports/midterm-report.md
