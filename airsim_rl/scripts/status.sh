#!/bin/bash
# 查看训练进度快照（只读，不会干扰正在跑的仿真）。
#
# 用法:
#   bash scripts/status.sh              # 最近一次后台训练
#   bash scripts/status.sh results/AirSimEnv-v42/SAC/run5   # 指定 run
set -u

cd "$(dirname "$0")/.." || exit 1
PY=${PY:-/data3/sunwencheng/miniconda3/envs/llamauav/bin/python}
exec "$PY" tools_status.py "$@"
