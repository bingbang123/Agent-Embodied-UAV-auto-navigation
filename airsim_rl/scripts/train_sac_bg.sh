#!/bin/bash
# 后台训练 CLSA-SAC：用 setsid + nohup 脱离终端会话，
# 这样关掉 SSH / 终端窗口也不会把训练杀掉（run5 就是这么死的）。
#
# 用法:
#   bash scripts/train_sac_bg.sh --total_steps 200000 --replay_size 20000
#   tail -f $(cat logs_bg/latest.log)     # 看进度
#   kill $(cat logs_bg/sac.pid)           # 停止
set -u

cd "$(dirname "$0")/.." || exit 1
PY=${PY:-/data3/sunwencheng/miniconda3/envs/llamauav/bin/python}
LOG_DIR=${LOG_DIR:-logs_bg}
mkdir -p "$LOG_DIR"

# 防止重复启动
if [ -f "$LOG_DIR/sac.pid" ] && kill -0 "$(cat "$LOG_DIR/sac.pid")" 2>/dev/null; then
  echo "已有训练在运行 (PID $(cat "$LOG_DIR/sac.pid"))，请先停止: kill $(cat "$LOG_DIR/sac.pid")" >&2
  exit 1
fi

if [ ! -x "$PY" ]; then
  echo "找不到 Python 解释器: $PY" >&2
  exit 1
fi

TS=$(date +%Y%m%d_%H%M%S)
LOG="$LOG_DIR/sac_$TS.log"
echo "$LOG" > "$LOG_DIR/latest.log"

export CUDA_LAUNCH_BLOCKING=${CUDA_LAUNCH_BLOCKING:-1}
setsid nohup "$PY" -u SAC.py "$@" > "$LOG" 2>&1 &
PID=$!
echo "$PID" > "$LOG_DIR/sac.pid"

echo "已后台启动 CLSA-SAC 训练"
echo "  PID  : $PID"
echo "  日志 : $LOG"
echo "  看进度: tail -f $LOG"
echo "  停止  : kill $PID"
