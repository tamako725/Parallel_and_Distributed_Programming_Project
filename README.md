# VGGT-1B / MTT S4000 部署（第 2 组，第 1 步）

本目录包含已验证的单卡 MUSA 部署脚本、环境记录和运行证据。模型名称是 `facebook/VGGT-1B`。

## 当前服务器直接复现

```bash
ssh -p 13653 root@connect.sha1.seetacloud.com
cd /root/autodl-tmp/vggt-group2
. ./env_musa.sh
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_OFFLINE=1
python run_vggt_musa.py \
  vggt/examples/kitchen/images/00.png \
  --output-dir outputs/deployment-smoke
```

输出：

- `outputs/deployment-smoke/summary.json`
- `outputs/deployment-smoke/predictions.pt`

## 从空环境部署

将本目录的以下文件复制到 `/root/autodl-tmp/vggt-group2/`：

- `setup_s4000.sh`
- `extract_s4000_wheels.py`
- `mccl_single_gpu_compat.c`
- `env_musa.sh`
- `run_vggt_musa.py`

执行：

```bash
cd /root/autodl-tmp/vggt-group2
chmod +x setup_s4000.sh
./setup_s4000.sh
```

首次运行会下载 VGGT-1B 权重。若服务器不能直连 Hugging Face，使用：

```bash
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DOWNLOAD_TIMEOUT=300
export HF_HUB_DISABLE_XET=1
```

详细版本、wheel 来源、校验和、兼容说明与验证结果见 `ENVIRONMENT.md`。连接密码与 VPN 信息不在本目录内，也不应提交。
