# VGGT-1B：MTT S4000 与 NVIDIA A100 部署

本仓库保存第 2 组 `facebook/VGGT-1B` 的两侧部署与运行证据。

- `main`：摩尔线程 MTT S4000 部署
- `a100`：在 `main` 基础上增加 NVIDIA A100 对照部署、测量与结果摘要

模型权重、虚拟环境、上游源码检出和完整预测张量不提交到 Git。

## A100 侧快速复现

登录 A100 服务器后：

```bash
cd /home/group2/Parallel_and_Distributed_Programming_Project
./deployment/setup_a100.sh
nvidia-smi
```

选择空闲 GPU 后运行；下面以物理 GPU 7 为例：

```bash
HF_HOME="$PWD/hf-cache" \
HF_HUB_OFFLINE=1 \
CUDA_VISIBLE_DEVICES=7 \
env-a100/bin/python deployment/run_vggt_a100.py \
  vggt/examples/kitchen/images/00.png \
  --output-dir outputs/a100-deployment \
  --warmup-runs 3 \
  --benchmark-runs 10
```

详细环境、固定版本、下载校验方法、测量定义和已验证结果见：

- `deployment/ENVIRONMENT_A100.md`
- `deployment/requirements-a100-lock.txt`
- `deployment/results/a100-summary.json`

A100 已验证稳态单图前向均值为 0.106941 s，峰值显存为 6978.74 MiB。

## 摩尔线程侧复现

摩尔侧原始部署材料仍保留在本分支：

- `deployment/ENVIRONMENT.md`
- `deployment/setup_s4000.sh`
- `deployment/run_vggt_musa.py`
- `deployment/requirements-lock.txt`
- `deployment/results/summary.json`

原服务器上的复现命令：

```bash
cd /root/autodl-tmp/vggt-group2
. ./env_musa.sh
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_OFFLINE=1
python run_vggt_musa.py \
  vggt/examples/kitchen/images/00.png \
  --output-dir outputs/deployment-smoke
```

连接凭据、VPN 信息和 GitHub token 不在仓库中，也不应提交。
