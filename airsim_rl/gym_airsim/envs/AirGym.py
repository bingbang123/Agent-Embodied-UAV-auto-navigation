"""AirSim + AeroVLA/TravelUAV 的点到点导航环境（gym 接口）。

观测：``[depth_stack, inform]``
    depth_stack : (4, H, H) float32，前视深度图的 4 帧堆叠，取值 0..255
    inform      : (9,) float32，归一化后的低维状态

inform（9 维）含义：
    0:1  Δx, Δy   —— 目标相对位置 / pos_scale
    2:4  Δz       —— 目标相对高度 / pos_scale
    3:6  vx, vy, vz —— 机体速度 / vel_scale
    6    yaw        —— 偏航角 / pi
    7    r_yaw      —— 机头与目标连线的夹角 / pi
    8    d          —— 到目标三维距离 / dist_scale

动作：``Discrete(10)``，见 ``settings.py`` 的动作表和论文 3.1.2 节。

奖励（论文式 3.1）：
    r = -0.03 * srel + v_h * cos(ω)   （cos(ω) >= 0 时）
    r = -0.03 * srel                  （否则）
    到达 +20；碰撞 / 超时 / 越界 -20。
"""

import collections
import math
import time

import gym
import numpy as np
from gym import spaces
from gym.utils import seeding

from settings_folder import settings
from gym_airsim.envs.airlearningclient import *
from gym_airsim.envs.aerovla_scene import AeroVLAScene


class AirSimEnv(gym.Env):
    """点到点视觉导航环境。"""

    def __init__(self, need_render=False, scene=None):
        self.stack_frames = int(settings.obs_stack_frames)
        self.depth_size = int(settings.obs_depth_size)
        self.inform_dim = int(settings.inform_dim)

        self.observation_space = spaces.Box(
            low=0.0, high=255.0,
            shape=(self.stack_frames, self.depth_size, self.depth_size),
            dtype=np.float32)

        if settings.control_mode == "moveByVelocity":
            self.action_space = spaces.Box(np.array([-0.3, -0.3], dtype=np.float32),
                                           np.array([+0.3, +0.3], dtype=np.float32),
                                           dtype=np.float32)
        else:
            self.action_space = spaces.Discrete(NUM_ACTIONS)

        self.scene_source = "aerovla" if scene is not None else getattr(settings, "scene_source", "aerovla")
        self.need_render = need_render
        self.viewer = None

        # ---------- 连接 AirSim ----------
        if self.scene_source == "aerovla":
            self.scene = scene if scene is not None else AeroVLAScene()
            print("[AirSimEnv] " + self.scene.describe())
            self.airgym = AirLearningClient(
                ip=self.scene.ip, port=self.scene.port,
                vehicle=self.scene.vehicle, camera=self.scene.nav_camera)
            self.game_config_handler = None
        else:
            # 旧的 airlearning-ue4 程序化室内竞技场
            from environment_randomization.game_config_handler_class import GameConfigHandler
            self.scene = None
            self.game_config_handler = GameConfigHandler()
            self.airgym = AirLearningClient()

        # ---------- 运行期变量 ----------
        self.episodeN = 0
        self.stepN = 0
        self.level = 0
        self.success = False
        self.route = None
        self.goal = np.zeros(3, dtype=np.float32)
        self.goal_xy = None
        self.relative_position = np.zeros(3, dtype=np.float32)
        self.velocity = np.zeros(3, dtype=np.float32)
        self.r_yaw = np.zeros(1, dtype=np.float32)
        self.speed = 0.0
        self.success_deque = collections.deque(maxlen=100)
        self._curriculum_episodes = 0

        self._max_steps = int(getattr(settings, "nb_max_episodes_steps", 500))
        self._arrive_radius = float(settings.success_distance_to_goal)

        self.seed()
        self.prev_state = self.init_state_f() if scene is None else None
        self.init_state = self.prev_state

    # ==================================================================
    # gym 接口
    # ==================================================================
    def seed(self, seed=None):
        self.np_random, seed = seeding.np_random(seed)
        self._rng = np.random.default_rng(seed)
        self.action_space.seed(seed)
        return [seed]

    def get_goal(self):
        return self.goal

    # 兼容旧名字
    getGoal = get_goal

    def get_space(self):
        return self.observation_space, self.action_space

    # ------------------------------------------------------------------
    def _inform(self):
        pos = self.airgym.drone_pos()
        rel = self.airgym.get_distance(self.goal, pos)
        self.relative_position = rel
        self.velocity = self.airgym.drone_velocity()
        yaw = self.airgym.get_yaw()
        self.r_yaw = self.airgym.goal_direction(self.goal, pos)
        self.speed = float(math.hypot(self.velocity[0], self.velocity[1]))

        inform = np.concatenate([
            rel / float(settings.inform_pos_scale),
            self.velocity / float(settings.inform_vel_scale),
            np.array([yaw / math.pi], dtype=np.float32),
            self.r_yaw / math.pi,
            np.array([float(np.linalg.norm(rel)) / float(settings.inform_dist_scale)],
                     dtype=np.float32),
        ])
        return inform.astype(np.float32)

    def state(self):
        return self._inform()

    def init_state_f(self):
        depths = []
        for _ in range(self.stack_frames):
            depths.append(self.airgym.read_depth())
            time.sleep(0.02)
        return [np.stack(depths).astype(np.float32), self._inform()]

    # ------------------------------------------------------------------
    def _reset_route(self, route=None, start_yaw=None):
        """选中一条航线并瞬移到起点。"""
        self.route = self.scene.sample_route(rng=self._rng) if route is None else route
        start = self.route["start"]
        goal = self.route["goal"]

        mode = getattr(settings, "aerovla_start_yaw", "goal")
        yaw = start_yaw
        if yaw is None and mode == "route":
            yaw = self.route.get("start_yaw")
        if yaw is None and getattr(settings, "random_start_yaw", False):
            yaw = float(self._rng.uniform(-math.pi, math.pi))
        if yaw is None:
            # 默认朝向终点，构成标准的点到点导航任务
            yaw = math.atan2(goal[1] - start[1], goal[0] - start[0])

        self.goal = np.array(goal, dtype=np.float32)
        self.reset_error = self.airgym.reset_to(start, yaw)

        self._max_steps = int(getattr(self.scene, "max_steps",
                                      settings.nb_max_episodes_steps))
        self._arrive_radius = float(getattr(self.scene, "arrive_radius",
                                            settings.success_distance_to_goal))

    def _maybe_advance_curriculum(self):
        """CLSA-SAC 的课程学习：跑满当前阶段若干集、成功率达标后放开更长的航线。"""
        if not getattr(settings, "curriculum_enabled", True):
            return
        if self.scene is None:
            return
        self._curriculum_episodes += 1
        min_episodes = int(getattr(settings, "curriculum_min_episodes", 0))
        if self._curriculum_episodes < min_episodes:
            return
        if not len(self.success_deque):
            return
        rate = sum(self.success_deque) / len(self.success_deque)
        if self.scene.advance_stage(rate):
            print("[curriculum] stage %d -> %d, 航线 %d/%d (成功率 %.2f)"
                  % (self.scene.stage - 1, self.scene.stage,
                     len(self.scene.active_routes()), len(self.scene), rate))
            self._curriculum_episodes = 0

    def reset(self, route=None, *, start_yaw=None):
        if self.scene_source == "aerovla":
            if route is None:
                self._maybe_advance_curriculum()
            self._reset_route(route, start_yaw)
        else:
            # 旧室内场景：域随机化 + 重建关卡
            self._legacy_reset()

        self.stepN = 0
        self.episodeN += 1
        self.success = False
        self.prev_state = self.init_state_f()
        return self.prev_state

    def _legacy_reset(self):
        if len(self.success_deque) > 0:
            rate = sum(self.success_deque) / len(self.success_deque)
            if rate > 0.7 and self.level == 0 and sum(self.success_deque) > 70:
                self.level = 1
            elif rate > 0.7 and self.level == 1 and sum(self.success_deque) > 70:
                self.level = 2
        self.randomize_env()
        self.airgym.unreal_reset()
        time.sleep(2)
        self.airgym.AirSim_reset()
        self.goal = np.array(
            [self.game_config_handler.get_cur_item("End")[0],
             self.game_config_handler.get_cur_item("End")[1],
             -self.game_config_handler.get_cur_item("End")[2]], dtype=np.float32)
        self.airgym.reset_to(self.goal, 0.0)

    # ------------------------------------------------------------------
    def computeReward(self, now):
        """论文式 3.1 的稠密奖励项。"""
        rel = self.airgym.get_distance(self.goal, now)
        srel = float(math.hypot(rel[0], rel[1]))       # xy 平面距离
        r = -float(settings.reward_dist_k) * srel
        if math.cos(float(self.r_yaw[0])) >= 0.0:
            r += self.speed * math.cos(float(self.r_yaw[0]))
        return float(r)

    def step(self, action, *, terminate_on_arrival=True):
        self.stepN += 1
        action = int(np.asarray(action).reshape(-1)[0])

        if settings.control_mode == "moveByVelocity":
            collided = self.airgym.take_continious_action(action)
        else:
            collided = self.airgym.take_discrete_action(action)

        inform = self._inform()
        depth = self.airgym.read_depth()

        stacked = list(self.prev_state[0][1:]) + [depth]
        state = [np.stack(stacked).astype(np.float32), inform]

        now = self.airgym.drone_pos()
        dist = self.airgym.distance_to_goal(self.goal, now)

        if terminate_on_arrival and dist <= self._arrive_radius:
            done = True
            self.success = True
            reward = float(settings.reward_goal)
            outcome = "success"
        elif collided:
            done = True
            self.success = False
            reward = float(settings.reward_collision)
            outcome = "collision"
        elif self.stepN >= self._max_steps:
            done = True
            self.success = False
            reward = float(settings.reward_timeout)
            outcome = "timeout"
        elif self.scene_source == "aerovla" and self.scene.out_of_bounds(now):
            done = True
            self.success = False
            reward = float(settings.reward_collision)
            outcome = "out_of_bounds"
        else:
            done = False
            self.success = False
            reward = self.computeReward(now)
            outcome = None

        if done:
            self.success_deque.append(1 if self.success else 0)

        self.prev_state = state
        info = {"dist": float(dist), "steps": self.stepN, "position": now.tolist(),
                "route": None if self.route is None else self.route["name"],
                "success": self.success, "outcome": outcome, "collided": bool(collided),
                "scene": None if self.scene is None else self.scene.name,
                "stage": None if self.scene is None else self.scene.stage,
                "reset_error": getattr(self, "reset_error", None)}
        return state, reward, done, info

    # ------------------------------------------------------------------
    # 旧室内场景的域随机化辅助接口（AeroVLA 模式下为 no-op）
    # ------------------------------------------------------------------
    def randomize_env(self):
        if self.game_config_handler is None:
            return
        vars_to_randomize = [k for k, v in settings.environment_change_frequency.items()
                             if (self.episodeN + 1) % v == 0]
        if vars_to_randomize:
            self.sampleGameConfig(*vars_to_randomize)

    def updateJson(self, *args):
        if self.game_config_handler is not None:
            self.game_config_handler.update_json(*args)

    def getItemCurGameConfig(self, key):
        if self.game_config_handler is None:
            return None
        return self.game_config_handler.get_cur_item(key)

    def setRangeGameConfig(self, *args):
        if self.game_config_handler is not None:
            self.game_config_handler.set_range(*args)

    def getRangeGameConfig(self, key):
        if self.game_config_handler is None:
            return None
        return self.game_config_handler.get_range(key)

    def sampleGameConfig(self, *arg):
        if self.game_config_handler is not None:
            self.game_config_handler.sample(*arg, np_random=self.np_random)

    # ------------------------------------------------------------------
    def render(self, mode="human", close=False):
        """2D 俯视渲染（可选，需要 gym 的 classic_control.rendering）。"""
        if not self.need_render:
            return None
        if self.viewer is None:
            try:
                from gym.envs.classic_control import rendering
            except ImportError:
                print("[AirSimEnv] 当前 gym 版本没有 classic_control.rendering，已关闭渲染。")
                self.need_render = False
                return None
            self.viewer = rendering.Viewer(1000, 1000)
            self._rendering = rendering
        rendering = getattr(self, "_rendering")

        goal = rendering.make_circle(30)
        goal.set_color(0.25, 0.78, 0.1)
        goal.add_attr(rendering.Transform(translation=(self.goal[0] * 10 + 500,
                                                       self.goal[1] * 10 + 500)))
        self.viewer.add_geom(goal)

        uav = rendering.make_circle(10)
        uav.set_color(0.78, 0.37, 0.66)
        now = self.airgym.drone_pos()
        uav.add_attr(rendering.Transform(translation=(now[0] * 10 + 500,
                                                      now[1] * 10 + 500)))
        self.viewer.add_geom(uav)
        return self.viewer.render(return_rgb_array=mode == "rgb_array")

    def close(self):
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None
