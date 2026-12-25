"""AeroVLA / TravelUAV 场景与航线加载器。

从 AirSim_Data 的场景注册表读取某个地图的：
  * 启动脚本 / AirSim settings / API 端口 / 车辆与相机名
  * 训练航线（start / goal / start_yaw）
  * 场景边界（bound_xy / min_z / max_z / max_steps）

坐标约定与 AeroVLA 的 route 完全一致：AirSim NED，z 向下为正。
配置里 min_z / max_z 指的是"离地高度"（altitude = -pos_z），不是 z 值。
"""

import json
import math
import os

from settings_folder import settings


def _pick(data, key, default=None):
    if isinstance(data, dict) and data.get(key) is not None:
        return data.get(key)
    return default


class AeroVLAScene(object):
    """一个 AeroVLA / TravelUAV 地图的场景描述。"""

    def __init__(self, scene_name=None, split=None, registry_path=None,
                 route_mode=None):
        self.name = scene_name or settings.aerovla_scene
        self.split = split or getattr(settings, "aerovla_split", "train")
        self.registry_path = registry_path or settings.aerovla_registry
        self.route_mode = route_mode or getattr(settings, "aerovla_route_mode", "cycle")

        if not os.path.isfile(self.registry_path):
            raise FileNotFoundError(
                "AeroVLA 场景注册表不存在: %s\n"
                "请先生成场景: python /data3/sunwencheng/AirSim_Data/tools/migrate_scenes.py"
                % self.registry_path)

        with open(self.registry_path, "r", encoding="utf-8") as fp:
            registry = json.load(fp)

        maps = registry.get("maps") or {}
        if self.name not in maps:
            raise KeyError("场景 %s 不在注册表中，可选: %s"
                           % (self.name, ", ".join(sorted(maps))))
        self.info = maps[self.name]

        # ---- 连接信息 ----
        self.port = int(_pick(self.info, "port",
                              _pick(registry, "port", getattr(settings, "port", 41452))))
        self.display = _pick(registry, "display", ":100")
        self.launcher = _pick(self.info, "launcher")
        self.settings_json = _pick(self.info, "settings")

        # ---- 每个地图的 env/observation/reward 配置 ----
        cfg_path = _pick(self.info, "config")
        if not cfg_path or not os.path.isfile(cfg_path):
            raise FileNotFoundError("场景 %s 的 RL 配置不存在: %s" % (self.name, cfg_path))
        with open(cfg_path, "r", encoding="utf-8") as fp:
            self.config = json.load(fp)

        env_cfg = self.config.get("env") or {}
        self.obs_cfg = self.config.get("observation") or {}
        self.reward_cfg = self.config.get("reward") or {}

        self.ip = _pick(env_cfg, "ip", settings.ip)
        self.vehicle = _pick(env_cfg, "vehicle", settings.vehicle_name)
        self.camera = _pick(env_cfg, "camera", settings.depth_camera)
        self.nav_camera = _pick(env_cfg, "nav_camera", self.camera)

        # ---- 任务参数（缺省回落到 settings 里的全局值）----
        self.arrive_radius = float(_pick(env_cfg, "arrive_radius",
                                        settings.success_distance_to_goal))
        self.max_steps = int(_pick(env_cfg, "max_steps",
                                   settings.nb_max_episodes_steps))
        self.min_altitude = float(_pick(env_cfg, "min_z", 0.3))
        self.max_altitude = float(_pick(env_cfg, "max_z", 150.0))
        self.bound_xy = float(_pick(env_cfg, "bound_xy", 250.0))

        # ---- 航线 ----
        self.routes = self._load_routes()
        # 课程学习：按起终点距离由短到长排序，作为难度递进的依据
        self._ordered = sorted(self.routes, key=self._route_distance)
        self._cursor = 0
        self.stage = 0

    # ------------------------------------------------------------------
    def _load_routes(self):
        key = "routes_all" if self.split == "all" else "routes_train"
        path = _pick(self.info, key)
        routes = None
        if path and os.path.isfile(path):
            with open(path, "r", encoding="utf-8") as fp:
                data = json.load(fp)
            routes = data.get("routes") if isinstance(data, dict) else data
        if not routes:
            routes = self.config.get("routes") or []
        if not routes:
            raise RuntimeError("场景 %s 没有可用航线（split=%s）" % (self.name, self.split))
        return list(routes)

    def __len__(self):
        return len(self.routes)

    def _route_distance(self, route):
        """起终点在 xy 平面上的距离，用于给航线排难度。"""
        dx = route["goal"][0] - route["start"][0]
        dy = route["goal"][1] - route["start"][1]
        return math.hypot(dx, dy)

    # ------------------------------------------------------------------
    # 课程学习
    # ------------------------------------------------------------------
    def stage_fractions(self):
        fracs = getattr(settings, "curriculum_stages", [1.0])
        return [float(f) for f in fracs]

    def stage_size(self):
        """当前阶段开放的航线条数。"""
        if not getattr(settings, "curriculum_enabled", True):
            return len(self._ordered)
        fracs = self.stage_fractions()
        fraction = fracs[min(self.stage, len(fracs) - 1)]
        return max(1, int(len(self._ordered) * fraction))

    def active_routes(self):
        """当前阶段可用的航线（由短到长）。"""
        return self._ordered[:self.stage_size()]

    def advance_stage(self, success_rate):
        """成功率达到阈值就进入下一阶段，返回是否升级成功。"""
        if self.stage >= len(self.stage_fractions()) - 1:
            return False
        if not getattr(settings, "curriculum_enabled", True):
            return False
        if float(success_rate) < float(getattr(settings, "curriculum_success_rate", 0.7)):
            return False
        self.stage += 1
        self._cursor = 0          # 重新从最短的航线开始
        return True

    # ------------------------------------------------------------------
    def sample_route(self, index=None, rng=None):
        """取一条航线（在当前课程阶段开放的航线中取）。index 指定序号；
        否则按 cycle/random 策略。"""
        active = self.active_routes()
        if index is not None:
            idx = int(index) % len(active)
        elif self.route_mode == "random" and rng is not None:
            idx = int(rng.integers(0, len(active)))
        else:
            idx = self._cursor % len(active)
            self._cursor += 1

        route = active[idx]
        yaw = route.get("start_yaw")
        return {
            "index": idx,
            "name": route.get("name", "route_%d" % idx),
            "start": tuple(float(v) for v in route["start"]),
            "goal": tuple(float(v) for v in route["goal"]),
            "start_yaw": None if yaw is None else float(yaw),
        }

    # ------------------------------------------------------------------
    def out_of_bounds(self, pos):
        """位置越界返回 True。pos 为 NED。"""
        altitude = -float(pos[2])
        if altitude < self.min_altitude or altitude > self.max_altitude:
            return True
        if abs(float(pos[0])) > self.bound_xy or abs(float(pos[1])) > self.bound_xy:
            return True
        return False

    def describe(self):
        return ("scene=%s split=%s routes=%d (stage %d: %d open) port=%d "
                "vehicle=%s camera=%s arrive=%.1fm max_steps=%d "
                "altitude=[%.1f, %.1f] bound_xy=%.0f"
                % (self.name, self.split, len(self.routes), self.stage,
                   len(self.active_routes()), self.port, self.vehicle,
                   self.nav_camera, self.arrive_radius, self.max_steps,
                   self.min_altitude, self.max_altitude, self.bound_xy))
