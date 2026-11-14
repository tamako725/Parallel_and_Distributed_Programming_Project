#!/bin/sh
export MUSA_HOME=/usr/local/musa
export PATH=/root/autodl-tmp/vggt-group2/env211/bin:/usr/local/musa/bin:${PATH}
export LD_LIBRARY_PATH=/usr/local/musa/lib:${LD_LIBRARY_PATH:-}
export LD_PRELOAD=/root/autodl-tmp/vggt-group2/libmccl_single_gpu_compat.so
export HF_HOME=/root/autodl-tmp/vggt-group2/hf-cache
