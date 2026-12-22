"""Train one policy across fixed TravelUAV maps using the paper's CL2 curriculum."""

from collections import deque
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import time

import numpy as np

from gym_airsim.envs.AirGym import AirSimEnv
from gym_airsim.envs.aerovla_scene import AeroVLAScene


class AeroVLACurriculum:
    """Three nested cohorts ordered by distance and a proxy for obstacle difficulty."""

    fractions = (0.25, 0.5, 1.0)
    thresholds = (0.60, 0.70)
    min_episodes_per_map = 30
    window = 100

    def __init__(self, names, episodes_per_map, port, display=None, graphics_adapter=None):
        if len(names) < 2 or len(set(names)) != len(names):
            raise ValueError("--scenes 需要至少两个不同的注册场景")
        if episodes_per_map < 1 or not 1024 <= port <= 65535:
            raise ValueError("--scene-episodes 必须为正数，--scene-port 必须在 1024–65535 之间")
        self.scenes = [AeroVLAScene(name, split="train") for name in names]
        self.episodes_per_map = episodes_per_map
        self.port = port
        self.display = display
        self.graphics_adapter = graphics_adapter
        self.routes = {}
        for scene in self.scenes:
            if scene.ip not in ("127.0.0.1", "localhost"):
                raise ValueError(f"{scene.name} 必须使用本地 AirSim 连接")
            for key in ("launcher", "settings", "routes_train"):
                path = scene.info.get(key)
                if not path or not Path(path).is_file():
                    raise FileNotFoundError(f"{scene.name} 缺少 {key}: {path}")
            scene.port = port
            self.routes[scene.name] = sorted(scene.routes, key=self.route_difficulty)

    @staticmethod
    def route_difficulty(route):
        straight = max(1.0, math.dist(route["start"], route["goal"]))
        # The registry's `path` is a scalar demonstration length in metres.
        path = max(straight, float(route.get("path") or straight))
        return path * (path / straight)

    def active_routes(self, scene, stage):
        routes = self.routes[scene.name]
        count = max(1, int(len(routes) * self.fractions[stage]))
        return routes[:count]

    def manifest(self):
        return {
            "simulator_port": self.port,
            "graphics_adapter": self.graphics_adapter,
            "episodes_per_map_block": self.episodes_per_map,
            "min_episodes_per_map": self.min_episodes_per_map,
            "window_per_map": self.window,
            "phase_thresholds": self.thresholds,
            "route_difficulty": "path_length * (path_length / straight_3d_distance)",
            "scenes": {
                scene.name: {
                    "arrive_radius": scene.arrive_radius,
                    "max_steps": scene.max_steps,
                    "stages": [
                        [route["name"] for route in self.active_routes(scene, stage)]
                        for stage in range(len(self.fractions))
                    ],
                }
                for scene in self.scenes
            },
        }


class AeroVLASimulator:
    """Manage a single owned simulator process on a private AirSim port."""

    def __init__(self, run_dir, *, port, display=None, graphics_adapter=None, seed=1,
                 configure_sensors=None):
        self.run_dir = Path(run_dir)
        self.port = port
        self.display = display
        self.graphics_adapter = graphics_adapter
        self.seed_value = seed
        self.configure_sensors = configure_sensors
        self.env = None
        self.scene = None
        self.process = None
        self.launch_index = 0

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def _port_open(self):
        try:
            with socket.create_connection(("127.0.0.1", self.port), timeout=0.5):
                return True
        except ConnectionRefusedError:
            return False

    def activate(self, scene, launch_index=None):
        if self.scene is scene:
            return
        self.close()
        if self._port_open():
            raise RuntimeError(f"AirSim 端口 {self.port} 已占用，请指定 --scene-port")

        scene_dir = self.run_dir.resolve() / "simulators" / scene.name
        scene_dir.mkdir(parents=True, exist_ok=True)
        if launch_index is None:
            launch_index = self.launch_index
        self.launch_index += 1
        settings_path = scene_dir / "settings.json"
        with open(scene.settings_json, encoding="utf-8") as fp:
            config = json.load(fp)
        config["ApiServerPort"] = self.port
        if self.configure_sensors is not None:
            self.configure_sensors(config, scene)
        settings_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
        launcher = Path(scene.launcher).resolve()
        command = (["/bin/bash", str(launcher)] if launcher.suffix == ".sh" else [str(launcher)])
        command += ["-RenderOffScreen", "-NoSound", "-NoVSync", f"-settings={settings_path}",
                    f"-abslog={scene_dir / f'unreal_{launch_index}.log'}"]
        if self.graphics_adapter is not None:
            command.append(f"-GraphicsAdapter={self.graphics_adapter}")
        log_path = scene_dir / f"launcher_{launch_index}.log"
        launch_env = os.environ.copy()
        launch_env["DISPLAY"] = self.display or launch_env.get("DISPLAY") or scene.display
        print(f"[maps] 启动 {scene.name}，端口 {self.port}，日志 {log_path}", flush=True)
        try:
            with log_path.open("wb") as log:
                self.process = subprocess.Popen(
                    command, cwd=launcher.parent, env=launch_env, stdout=log,
                    stderr=subprocess.STDOUT, start_new_session=True)
            deadline = time.monotonic() + 120
            while self.process.poll() is None and time.monotonic() < deadline:
                if self._port_open():
                    scene.port = self.port
                    self.env = AirSimEnv(scene=scene)
                    self.env.seed(self.seed_value + launch_index)
                    self.scene = scene
                    return
                time.sleep(0.5)
            code = self.process.poll()
            failure = "120 秒内未就绪" if code is None else f"已退出（退出码 {code}）"
            raise RuntimeError(f"TravelUAV {scene.name} {failure}，请查看 {log_path}")
        except (Exception, KeyboardInterrupt):
            self.close()
            raise

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env.airgym.client.client.close()
            self.env = None
        self.scene = None
        if self.process is not None:
            process = self.process
            self.process = None
            self._signal_process_group(process, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._signal_process_group(process, signal.SIGKILL)
                process.wait()
            deadline = time.monotonic() + 5
            while self._port_open() and time.monotonic() < deadline:
                time.sleep(0.1)
            # TravelUAV shell launchers may exit before their Unreal child.
            if self._port_open():
                self._signal_process_group(process, signal.SIGKILL)
                deadline = time.monotonic() + 5
                while self._port_open() and time.monotonic() < deadline:
                    time.sleep(0.1)

    @staticmethod
    def _signal_process_group(process, sig):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            pass


class AeroVLATrainingEnv(AeroVLASimulator):
    """Rotate simulators at episode boundaries and keep one training environment API."""

    def __init__(self, curriculum, run_dir, seed):
        super().__init__(run_dir, port=curriculum.port, display=curriculum.display,
                         graphics_adapter=curriculum.graphics_adapter, seed=seed)
        self.course = curriculum
        self.rng = np.random.default_rng(seed)
        self.stage = 0
        self.episodes = 0
        self.results = {s.name: deque(maxlen=curriculum.window) for s in curriculum.scenes}
        self.route_orders = {s.name: deque() for s in curriculum.scenes}

    @property
    def observation_space(self):
        return self.env.observation_space

    @property
    def action_space(self):
        return self.env.action_space

    def __enter__(self):
        self.activate(self.course.scenes[0], launch_index=0)
        return self

    def reset(self):
        if self.stage < len(self.course.thresholds) and all(
                len(history) >= self.course.min_episodes_per_map for history in self.results.values()):
            rate = sum(sum(h) / len(h) for h in self.results.values()) / len(self.results)
            if rate >= self.course.thresholds[self.stage]:
                self.stage += 1
                print(f"[curriculum] 进入阶段 {self.stage + 1}，地图等权成功率 {rate:.2%}", flush=True)
                for history in self.results.values():
                    history.clear()
                for order in self.route_orders.values():
                    order.clear()

        scene_index = self.episodes // self.course.episodes_per_map % len(self.course.scenes)
        scene = self.course.scenes[scene_index]
        self.activate(scene, launch_index=self.episodes)
        order = self.route_orders[scene.name]
        routes = self.course.active_routes(scene, self.stage)
        if not order:
            order.extend(self.rng.permutation(len(routes)).tolist())
        return self.env.reset(route=routes[order.popleft()])

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        info["stage"] = self.stage
        if done:
            history = self.results[self.scene.name]
            history.append(info["success"])
            info["scene_success_rate"] = sum(history) / len(history)
            self.episodes += 1
        return obs, reward, done, info
