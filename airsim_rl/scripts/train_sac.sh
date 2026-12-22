#!/bin/bash
# 在 AeroVLA 场景上训练 CLSA-SAC（论文主算法）。
#
# 用法:
#   bash scripts/train_sac.sh                                    # 默认参数
#   bash scripts/train_sac.sh --total_steps 50000 --replay_size 8000
#   bash scripts/train_sac.sh --no_sattn                         # 关闭自注意力做消融
#
# 注意: 依赖装在 llamauav conda 环境里，系统 python3 没有 torch/airsim/gym。
set -u

cd "$(dirname "$0")/.." || exit 1

PY=${PY:-/data3/sunwencheng/miniconda3/envs/llamauav/bin/python}

if [ ! -x "$PY" ]; then
  echo "找不到 conda 环境的 python: $PY" >&2
  echo "请设置 PY 变量或先 conda activate llamauav 再运行" >&2
  exit 1
fi

export CUDA_LAUNCH_BLOCKING=${CUDA_LAUNCH_BLOCKING:-1}
exec "$PY" -u SAC.py "$@"
