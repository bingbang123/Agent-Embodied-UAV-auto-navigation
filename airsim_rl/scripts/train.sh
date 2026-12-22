#!/bin/bash
# 在 AeroVLA 场景上训练导航策略。
#
# 用法:
#   bash scripts/train.sh                                  # 默认 PPO
#   bash scripts/train.sh --num_env_steps 20000 --episode_length 256
#   bash scripts/train.sh --preview                        # 有显示环境时才开
set -u

cd "$(dirname "$0")/.." || exit 1

PY=${PY:-/data3/sunwencheng/miniconda3/envs/llamauav/bin/python}

# 先确认 AirSim 场景已就绪，避免训练进程直接卡在连接上
if ! "$PY" - <<'EOF' >/dev/null 2>&1
import sys
import airsim
sys.exit(0 if airsim.MultirotorClient(ip="127.0.0.1", port=41452, timeout_value=3).ping() else 1)
EOF
then
  echo "AirSim 场景未就绪 (127.0.0.1:41452)。请先执行: bash scripts/start_scene.sh" >&2
  exit 1
fi

export CUDA_LAUNCH_BLOCKING=${CUDA_LAUNCH_BLOCKING:-1}
exec "$PY" -u train_ppo.py "$@"
