#!/bin/bash
# 启动 AeroVLA / TravelUAV 场景并等待 AirSim API 就绪。
#
# 用法:
#   bash scripts/start_scene.sh                 # 默认 Japanese_Street
#   SCENE=Carla_Town01 bash scripts/start_scene.sh
#   bash scripts/start_scene.sh --list          # 列出所有可用场景
set -u

PY=${PY:-/data3/sunwencheng/miniconda3/envs/llamauav/bin/python}
MANAGER=/data3/sunwencheng/AirSim_Data/tools/scene_manager.py

if [ ! -f "$MANAGER" ]; then
  echo "找不到场景管理器: $MANAGER" >&2
  echo "请先生成场景: python /data3/sunwencheng/AirSim_Data/tools/migrate_scenes.py" >&2
  exit 1
fi

if [ "${1:-}" = "--list" ]; then
  exec "$PY" "$MANAGER" list
fi

SCENE=${SCENE:-${1:-Japanese_Street}}
exec "$PY" "$MANAGER" start "$SCENE"
