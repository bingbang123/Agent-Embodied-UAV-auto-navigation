"""AirSim 客户端封装（AirSim 1.8.1 + AeroVLA / TravelUAV 场景）。

只使用 AirSim 官方 API，不再依赖打补丁的 client（旧 airlearning-ue4 版本里的
getPitchRollYaw / getPosition / resetUnreal 都不是官方接口）。

动作空间：10 维离散（论文 3.1.2 节）
    0  左偏航  +15 deg/s
    1  右偏航  -15 deg/s
    2  前进    1.0 m/s
    3  前进    1.5 m/s
    4  前进 1.0 m/s + 左偏航
    5  前进 1.5 m/s + 左偏航
    6  前进 1.0 m/s + 右偏航
    7  前进 1.5 m/s + 右偏航
    8  上升    0.5 m/s
    9  下降    0.5 m/s

前向/弧线动作使用机体坐标系速度指令，因此"前进+偏航"是一条真正的弧线轨迹；
偏航和升降分别用 rotateByYawRateAsync / 纯 z 速度指令。
"""

import math
import time

import airsim
import cv2
import numpy as np

from settings_folder import settings


ACTION_NAMES = {
    0: "yaw_left",
    1: "yaw_right",
    2: "forward_slow",
    3: "forward_fast",
    4: "forward_slow_yaw_left",
    5: "forward_fast_yaw_left",
    6: "forward_slow_yaw_right",
    7: "forward_fast_yaw_right",
    8: "up",
    9: "down",
}

ACTION_DESC = {
    0: "左偏航 15°/s",
    1: "右偏航 15°/s",
    2: "前进 1.0 m/s",
    3: "前进 1.5 m/s",
    4: "前进 1.0 m/s + 左偏航",
    5: "前进 1.5 m/s + 左偏航",
    6: "前进 1.0 m/s + 右偏航",
    7: "前进 1.5 m/s + 右偏航",
    8: "上升 0.5 m/s",
    9: "下降 0.5 m/s",
}

NUM_ACTIONS = 10


class AirLearningClient(object):
    """把 AirSim 的多旋翼接口包成 RL 需要的"状态读取 + 离散动作执行"。"""

    def __init__(self, ip=None, port=None, vehicle=None, camera=None,
                 depth_size=None, depth_max=None, auto_takeoff=False):
        self.ip = ip or settings.ip
        self.port = int(port or getattr(settings, "port", 41452))
        self.vehicle = vehicle or settings.vehicle_name
        self.camera = camera or settings.depth_camera
        self.depth_size = int(depth_size or settings.obs_depth_size)
        self.depth_max = float(depth_max or settings.depth_max)

        self.client = airsim.MultirotorClient(ip=self.ip, port=self.port,
                                              timeout_value=15)
        if not self.client.ping():
            raise RuntimeError(
                "无法连接 AirSim (%s:%d)。请先启动场景，例如:\n"
                "  python /data3/sunwencheng/AirSim_Data/tools/scene_manager.py start %s"
                % (self.ip, self.port, getattr(settings, "aerovla_scene", "")))

        self.client.confirmConnection()
        self.client.enableApiControl(True, vehicle_name=self.vehicle)
        self.client.armDisarm(True, vehicle_name=self.vehicle)

        self.last_depth = np.zeros((self.depth_size, self.depth_size), dtype=np.float32)
        self._base_collision_ts = 0

        if auto_takeoff:
            if self.drone_pos()[2] > -1.0:      # NED:z>-1 说明离地不足 1m
                self.client.takeoffAsync(timeout_sec=20,
                                         vehicle_name=self.vehicle).join()
            self.client.hoverAsync(vehicle_name=self.vehicle)

        self.reset_collision_baseline()

    # ==================================================================
    # 状态读取
    # ==================================================================
    def _multirotor_state(self):
        return self.client.getMultirotorState(vehicle_name=self.vehicle)

    def _kinematics(self):
        return self._multirotor_state().kinematics_estimated

    def drone_pos(self):
        """返回 NED 位置 (x, y, z)，z 向下为正。"""
        p = self._kinematics().position
        return np.array([p.x_val, p.y_val, p.z_val], dtype=np.float32)

    def drone_velocity(self):
        v = self._kinematics().linear_velocity
        return np.array([v.x_val, v.y_val, v.z_val], dtype=np.float32)

    def get_yaw(self):
        """偏航角（弧度）。NED 下 0=朝北(x 正)，正向为顺时针(向右)。"""
        _, _, yaw = airsim.to_eularian_angles(self._kinematics().orientation)
        return float(yaw)

    def get_altitude(self):
        """离地高度 = -z。"""
        return float(-self.drone_pos()[2])

    def get_distance(self, goal, pos=None):
        """到目标点的三维相对位移 [dx, dy, dz]。"""
        pos = self.drone_pos() if pos is None else np.asarray(pos, dtype=np.float32)
        return np.array([goal[0] - pos[0],
                         goal[1] - pos[1],
                         goal[2] - pos[2]], dtype=np.float32)

    def distance_to_goal(self, goal, pos=None):
        return float(np.linalg.norm(self.get_distance(goal, pos)))

    def goal_direction(self, goal, pos=None):
        """机头方向与"机头->目标"连线的夹角（弧度，范围 -pi..pi）。"""
        pos = self.drone_pos() if pos is None else np.asarray(pos, dtype=np.float32)
        yaw = self.get_yaw()
        bearing = math.atan2(goal[1] - pos[1], goal[0] - pos[0])
        pitch, roll, _ = airsim.to_eularian_angles(self._kinematics().orientation)
        del pitch, roll
        return np.array([math.atan2(math.sin(bearing - yaw),
                                    math.cos(bearing - yaw))], dtype=np.float32)

    def read_depth(self):
        """前视深度图：裁剪到 depth_max，线性映射到 0..255，缩放到 depth_size²。"""
        responses = self.client.simGetImages(
            [airsim.ImageRequest(self.camera, airsim.ImageType.DepthPlanar, True, False)],
            vehicle_name=self.vehicle)
        if not responses or responses[0].width == 0 or responses[0].height == 0:
            return self.last_depth
        resp = responses[0]
        depth = np.asarray(resp.image_data_float, dtype=np.float32)
        depth = depth.reshape(resp.height, resp.width)
        depth = np.clip(depth, 0.0, self.depth_max) / self.depth_max * 255.0
        depth = cv2.resize(depth, (self.depth_size, self.depth_size),
                           interpolation=cv2.INTER_AREA)
        self.last_depth = depth.astype(np.float32)
        return self.last_depth

    def min_depth(self):
        """当前前视深度图的最小值（米），用于碰撞辅助判断。"""
        responses = self.client.simGetImages(
            [airsim.ImageRequest(self.camera, airsim.ImageType.DepthPlanar, True, False)],
            vehicle_name=self.vehicle)
        if not responses or responses[0].width == 0:
            return self.depth_max
        resp = responses[0]
        depth = np.asarray(resp.image_data_float, dtype=np.float32)
        if depth.size == 0:
            return self.depth_max
        return float(np.min(depth))

    # ==================================================================
    # 碰撞
    # ==================================================================
    def collision_timestamp(self):
        """AirSim 的碰撞事件时间戳(ns)。

        注意：本场景(TravelUAV)里 trip_stats.collision_count 恒为 0、
        CollisionInfo.has_collided 会粘滞，两者都不能用于碰撞判定；
        实测 time_stamp 在无碰撞时保持不变、发生碰撞时才会跳变。
        """
        try:
            return int(self.client.simGetCollisionInfo(
                vehicle_name=self.vehicle).time_stamp)
        except Exception:
            return 0

    def reset_collision_baseline(self):
        self._base_collision_ts = self.collision_timestamp()

    def collision(self, min_depth=None):
        """碰撞判定：时间戳跳变 + 前方深度足够近 双重确认。

        只看时间戳会误报——上一集撞击的延迟上报事件会落在下一集开头。
        """
        if self.collision_timestamp() == getattr(self, "_base_collision_ts", 0):
            return False
        if min_depth is None:
            min_depth = self.min_depth()
        return min_depth < 2.0

    # ==================================================================
    # 时间同步
    # ==================================================================
    def sim_timestamp(self):
        return self._multirotor_state().timestamp

    def wait_sim(self, duration):
        """等待仿真时间推进 duration 秒（带墙钟上限，防止场景卡死时死等）。"""
        t0 = self.sim_timestamp()
        deadline = time.time() + max(duration * 10.0, duration + 2.0)
        while (self.sim_timestamp() - t0) < duration * 1e9:
            if time.time() > deadline:
                break
            time.sleep(0.02)

    def wait_settle(self, timeout=2.0, vel_tol=None):
        vel_tol = float(getattr(settings, "settle_vel", 0.5)) if vel_tol is None else vel_tol
        deadline = time.time() + timeout
        while time.time() < deadline:
            if float(np.linalg.norm(self.drone_velocity())) <= vel_tol:
                return
            time.sleep(0.02)

    def wait_at(self, target, timeout=4.0, tol=0.5):
        """等待瞬移真正生效：轮询位置直到落点接近目标。

        不能用 wait_settle 代替——刚发完 simSetVehiclePose 时速度本来就接近 0，
        wait_settle 会立刻返回，此时读到的是"瞬移前"的旧位置。
        """
        goal = np.asarray(target, dtype=np.float32)
        deadline = time.time() + timeout
        while time.time() < deadline:
            if float(np.linalg.norm(self.drone_pos() - goal)) <= tol:
                return True
            time.sleep(0.05)
        return False

    # ==================================================================
    # reset / 归位
    # ==================================================================
    def brake(self, duration=None):
        duration = float(getattr(settings, "act_brake_duration", 0.2) if duration is None
                         else duration)
        if duration <= 0.0:
            return
        self.client.moveByVelocityAsync(
            0.0, 0.0, 0.0, duration,
            drivetrain=airsim.DrivetrainType.MaxDegreeOfFreedom,
            yaw_mode=airsim.YawMode(is_rate=True, yaw_or_rate=0.0),
            vehicle_name=self.vehicle)
        self.wait_sim(duration)

    def _teleport(self, target, yaw_rad):
        pose = airsim.Pose(
            airsim.Vector3r(float(target[0]), float(target[1]), float(target[2])),
            airsim.to_quaternion(0.0, 0.0, float(yaw_rad)))
        self.client.simSetVehiclePose(pose, True, vehicle_name=self.vehicle)
        self.client.enableApiControl(True, vehicle_name=self.vehicle)
        self.client.armDisarm(True, vehicle_name=self.vehicle)

    def reset_to(self, start, yaw_rad=None):
        """把无人机瞬移到航线起点并转向指定朝向，返回归位误差(米)。"""
        yaw_rad = 0.0 if yaw_rad is None else float(yaw_rad)
        goal = np.asarray(start, dtype=np.float32)

        # simSetVehiclePose 会保留速度，先刹车再瞬移
        self.brake(0.5)
        self._teleport(goal, yaw_rad)
        self.brake(0.2)
        self.client.hoverAsync(vehicle_name=self.vehicle)
        # 瞬移是异步生效的，必须按"位置"确认落点；按"速度"判稳会立刻返回并读到旧位置，
        # 从而误报出十几米甚至上百米的偏差（实测）。
        landed = self.wait_at(goal, timeout=4.0, tol=0.5)
        self.wait_settle(timeout=2.0)
        err = float(np.linalg.norm(self.drone_pos() - goal))

        # 确实没落到位才说明无人机卡进了建筑/车辆内部（UE4 会拒绝瞬移）。
        # 处理办法：先抬到高空脱离几何体，再落回目标点。
        if not landed or err > 1.0:
            # 15m 只够脱离低矮物体，碰上高层建筑仍会卡住；抬到 60m 上空再落回
            print("[AirLearningClient] 归位偏差 %.1fm，抬升到高空脱离几何体" % err)
            recovery = float(getattr(settings, "recovery_altitude", 60.0))
            high = (goal[0], goal[1], -recovery)
            self._teleport(high, yaw_rad)
            self.brake(0.2)
            self.client.hoverAsync(vehicle_name=self.vehicle)
            self.wait_at(high, timeout=4.0, tol=3.0)
            self._teleport(goal, yaw_rad)
            self.brake(0.2)
            self.client.hoverAsync(vehicle_name=self.vehicle)
            self.wait_at(goal, timeout=4.0, tol=0.5)
            err = float(np.linalg.norm(self.drone_pos() - goal))

            if err > 1.0:
                # 仍然卡住 -> 硬复位整个仿真, 再瞬移到起点
                print("[AirLearningClient] 归位仍偏差 %.1fm，执行 hard_reset 后重试" % err)
                if self.hard_reset():
                    self._teleport(goal, yaw_rad)
                    self.brake(0.2)
                    self.client.hoverAsync(vehicle_name=self.vehicle)
                    self.wait_at(goal, timeout=5.0, tol=0.5)
                    err = float(np.linalg.norm(self.drone_pos() - goal))
                if err > 1.0:
                    print("[AirLearningClient] 警告: 归位仍偏差 %.1fm" % err)

        self.reset_collision_baseline()
        self.last_depth = np.zeros((self.depth_size, self.depth_size), dtype=np.float32)
        return err

    def hard_reset(self):
        """兜底复位：直接调用 AirSim 的 reset() 把无人机恢复到初始状态。

        无人机撞进建筑后，simSetVehiclePose 会被 UE4 拒绝，
        这时只能靠 sim reset 才能把它解救出来。
        """
        try:
            self.client.reset()
            time.sleep(1.0)
            self.client.confirmConnection()
            self.client.enableApiControl(True, vehicle_name=self.vehicle)
            self.client.armDisarm(True, vehicle_name=self.vehicle)
            return True
        except Exception as exc:
            print("[AirLearningClient] hard_reset 失败: %s" % exc)
            return False

    def unreal_reset(self):
        """旧 airlearning-ue4 场景重建接口；官方 AirSim 没有该 RPC，直接跳过。"""
        reset_unreal = getattr(self.client, "resetUnreal", None)
        if callable(reset_unreal):
            reset_unreal(1.5, 2.5)

    def AirSim_reset(self):
        self.client.confirmConnection()
        self.client.enableApiControl(True, vehicle_name=self.vehicle)
        self.client.armDisarm(True, vehicle_name=self.vehicle)
        self.reset_collision_baseline()

    # ==================================================================
    # 10 维离散动作
    # ==================================================================
    def _forward(self, speed, yaw_rate=0.0, duration=None):
        """机体坐标系前向速度 +（可选）偏航角速率 -> 直线或弧线，高度保持不变。"""
        duration = float(settings.action_duration if duration is None else duration)
        self.client.moveByVelocityBodyFrameAsync(
            float(speed), 0.0, 0.0, duration,
            drivetrain=airsim.DrivetrainType.MaxDegreeOfFreedom,
            yaw_mode=airsim.YawMode(is_rate=True, yaw_or_rate=float(yaw_rate)),
            vehicle_name=self.vehicle)
        self.wait_sim(duration)

    def _yaw_rate(self, rate_deg, duration=None):
        """原地按角速率偏航（deg/s，正=顺时针/右）。"""
        duration = float(settings.action_duration if duration is None else duration)
        self.client.rotateByYawRateAsync(float(rate_deg), duration,
                                        vehicle_name=self.vehicle)
        self.wait_sim(duration)

    def _vertical(self, vz, duration=None):
        """纯升降；NED 下 vz<0 为上升。水平速度锁 0。"""
        duration = float(settings.action_duration if duration is None else duration)
        self.client.moveByVelocityAsync(
            0.0, 0.0, float(vz), duration,
            drivetrain=airsim.DrivetrainType.MaxDegreeOfFreedom,
            yaw_mode=airsim.YawMode(is_rate=True, yaw_or_rate=0.0),
            vehicle_name=self.vehicle)
        self.wait_sim(duration)

    def take_discrete_action(self, action):
        """执行 10 维离散动作之一，返回是否发生碰撞。"""
        a = int(action)
        if a not in ACTION_NAMES:
            raise ValueError("非法动作 %s，合法范围 0..%d" % (action, NUM_ACTIONS - 1))

        d = float(settings.action_duration)
        slow = float(settings.act_fw_slow)
        fast = float(settings.act_fw_fast)
        rate = float(settings.act_yaw_rate)

        if a == 0:                                   # 左偏航（逆时针）
            self._yaw_rate(-rate, d)
        elif a == 1:                                 # 右偏航（顺时针）
            self._yaw_rate(+rate, d)
        elif a == 2:                                 # 前进 1.0 m/s
            self._forward(slow, 0.0, d)
        elif a == 3:                                 # 前进 1.5 m/s
            self._forward(fast, 0.0, d)
        elif a == 4:                                 # 弧线：前进 1.0 + 左偏航
            self._forward(slow, -rate, d)
        elif a == 5:                                 # 弧线：前进 1.5 + 左偏航
            self._forward(fast, -rate, d)
        elif a == 6:                                 # 弧线：前进 1.0 + 右偏航
            self._forward(slow, +rate, d)
        elif a == 7:                                 # 弧线：前进 1.5 + 右偏航
            self._forward(fast, +rate, d)
        elif a == 8:                                 # 上升
            self._vertical(-float(settings.act_up_spd), d)
        elif a == 9:                                 # 下降
            self._vertical(+float(settings.act_down_spd), d)

        self.brake()
        return self.collision()

    # ==================================================================
    # 连续动作（保留原有的 moveByVelocity 模式）
    # ==================================================================
    def take_continious_action(self, action):
        if settings.control_mode != "moveByVelocity":
            raise NotImplementedError(
                "连续动作只在 control_mode='moveByVelocity' 下可用，当前为 %r"
                % (settings.control_mode,))
        action = np.clip(np.asarray(action, dtype=np.float32).reshape(-1), -0.3, 0.3)
        v = self.drone_velocity()
        v_x = v[0] + action[0]
        v_y = v[1] + action[1]
        self.client.moveByVelocityZAsync(
            float(v_x), float(v_y), float(self.drone_pos()[2]),
            float(getattr(settings, "vel_duration", 0.4)),
            drivetrain=airsim.DrivetrainType.MaxDegreeOfFreedom,
            yaw_mode=airsim.YawMode(is_rate=True, yaw_or_rate=0.0),
            vehicle_name=self.vehicle).join()
        return self.collision()
