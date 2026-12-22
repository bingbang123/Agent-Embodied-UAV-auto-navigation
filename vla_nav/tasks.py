"""Navigation tasks separate simulator targets from student instructions."""

import json
import math
from pathlib import Path
import re

from ._rl_imports import add_rl_import_path


SPLITS = ("train", "val", "test")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                       encoding="utf-8")
    pending.replace(path)


def route_key(scene, start, goal):
    endpoints = sorted(tuple(round(float(x), 2) for x in end) for end in (start, goal))
    return json.dumps([scene, *endpoints], separators=(",", ":"), ensure_ascii=False)


def load_tasks(path):
    tasks = read_json(path)
    if not isinstance(tasks, list) or not tasks:
        raise ValueError("任务清单应为非空 JSON 数组")
    ids = set()
    groups = {}
    for task in tasks:
        if not isinstance(task, dict):
            raise ValueError("每条任务应为 JSON 对象")
        task_id = task.get("id")
        if not isinstance(task_id, str) or not re.fullmatch(r"[\w-]+", task_id):
            raise ValueError(f"无效任务 ID: {task_id!r}")
        if task_id in ids:
            raise ValueError(f"重复任务 ID: {task_id}")
        ids.add(task_id)
        if not isinstance(task.get("scene"), str) or not task["scene"]:
            raise ValueError(f"{task_id} 缺少场景名")
        if not isinstance(task.get("instruction"), str) or not task["instruction"].strip():
            raise ValueError(f"{task_id} 缺少语言指令")
        if task.get("split") not in SPLITS:
            raise ValueError(f"{task_id} 的 split 应为 train、val 或 test")
        if "route" in task:
            if not isinstance(task["route"], str) or not task["route"] or "start" in task or "goal" in task:
                raise ValueError(f"{task_id} 应提供航线 ID 或起终点，两种写法任选一种")
        else:
            for key in ("start", "goal"):
                xyz = task.get(key)
                if not isinstance(xyz, list) or len(xyz) != 3 or not all(
                        isinstance(v, (int, float)) and math.isfinite(v) for v in xyz):
                    raise ValueError(f"{task_id} 的 {key} 应为三个有限的 NED 坐标")
        yaw = task.get("yaw_rad", 0)
        if not isinstance(yaw, (int, float)) or not math.isfinite(yaw):
            raise ValueError(f"{task_id} 的 yaw_rad 应为有限弧度值")
        if "group" in task:
            if not isinstance(task["group"], str) or not task["group"].strip():
                raise ValueError(f"{task_id} 的 group 应为非空字符串")
            split = groups.setdefault(task["group"], task["split"])
            if split != task["split"]:
                raise ValueError(f"任务组 {task['group']} 出现在多个数据划分")
    return tasks


def resolve_tasks(tasks):
    add_rl_import_path()
    from gym_airsim.envs.aerovla_scene import AeroVLAScene

    scenes, routes, partitions, resolved = {}, {}, {}, []
    for task in tasks:
        name = task["scene"]
        if name not in scenes:
            scene = scenes[name] = AeroVLAScene(name, split="all")
            routes[name] = {route["name"]: route for route in scene.routes}
        scene = scenes[name]
        if "route" in task:
            route_name = task["route"]
            if "/" not in route_name:
                route_name = f"{name}/{route_name}"
            if route_name not in routes[name]:
                raise ValueError(f"{task['id']} 的航线 {route_name} 不在场景注册表中")
            route = routes[name][route_name]
        else:
            route = {"name": f"{name}/{task['id']}", "start": task["start"], "goal": task["goal"]}
        if math.dist(route["start"], route["goal"]) <= scene.arrive_radius:
            raise ValueError(f"{task['id']} 的起点已经在目标到达半径内")
        if scene.out_of_bounds(route["start"]) or scene.out_of_bounds(route["goal"]):
            raise ValueError(f"{task['id']} 的起终点超出地图边界")
        # Reversed or identical endpoint pairs must stay in one split.
        key = route_key(name, route["start"], route["goal"])
        if partitions.setdefault(key, task["split"]) != task["split"]:
            raise ValueError(f"{task['id']} 的起终点与另一数据划分重复")
        # An explicit or demonstration yaw avoids disclosing the target direction at reset.
        yaw = task.get("yaw_rad", route.get("start_yaw"))
        if yaw is None:
            raise ValueError(f"{task['id']} 请提供 yaw_rad，显式起终点需要与目标无关的初始朝向")
        resolved.append((task, scene, route, yaw))
    return resolved
