"""AirSim local navigation with continuous body-frame flight commands."""
import math
import time

import airsim
import numpy as np
from gym import spaces

from settings_folder import settings

PERIOD = 0.4
LIMITS = np.array([4.0, 1.5, 45.0], dtype=np.float32)
COMMANDS = ("forward_m_s", "down_m_s", "yaw_deg_s")


def invalid_planar(depth):
    # Some packaged maps return a uniform 1.0 m buffer even as the vehicle moves.
    return np.allclose(depth, 255.0 / settings.depth_max, rtol=0, atol=1e-4)


def lidar_depth(airgym):
    """Project sensor-local NED returns into a coarse forward range map."""
    import cv2
    from vla_nav.sensors import LIDAR_NAME
    for _ in range(10):
        scan = airgym.client.getLidarData(lidar_name=LIDAR_NAME, vehicle_name=airgym.vehicle)
        xyz = np.asarray(scan.point_cloud, dtype=np.float32).reshape(-1, 3)
        xyz = xyz[np.isfinite(xyz).all(axis=1)]
        if len(xyz) and scan.time_stamp:
            break
        time.sleep(0.05)
    else:
        raise RuntimeError("No valid LiDAR scan for depth fallback")
    x, y, z = xyz.T
    keep = (x > 0) & (np.abs(y) < x)
    # The scanner is 30 cm above the body. Align the mid-row with the flight plane.
    u = y[keep] / x[keep]
    v = (z[keep] - 0.3) / x[keep]
    grid = np.full((32, 32), settings.depth_max, dtype=np.float32)
    inside = np.abs(v) < 1
    row = np.clip(((v[inside] + 1) * 16).astype(int), 0, 31)
    col = np.clip(((u[inside] + 1) * 16).astype(int), 0, 31)
    np.minimum.at(grid, (row, col), x[keep][inside])
    return cv2.resize(grid, (airgym.depth_size, airgym.depth_size),
                      interpolation=cv2.INTER_NEAREST) * (255.0 / settings.depth_max)


def budget(route):
    # Allow for turns and vertical motion even when the demonstration path is short.
    distance = math.dist(route["start"], route["goal"])
    path = max(distance, float(route.get("path") or 0))
    climb = abs(route["goal"][2] - route["start"][2])
    return math.ceil(35 + 1.8 * (path / LIMITS[0] + climb / LIMITS[1]) / PERIOD)


def clearance(image):
    h, w = image.shape
    corridor = image[3*h//8:5*h//8, 3*w//8:5*w//8]
    return float(np.percentile(corridor, 5)) * settings.depth_max / 255


def command(obs, residual):
    """Bound SAC corrections around a goal tracker that slows near obstacles."""
    images, state = obs
    angle = float(state[7]) * math.pi
    dx, dy, dz = state[:3] * settings.inform_pos_scale
    distance = math.hypot(dx, dy)
    depth = images[-1]
    free = clearance(depth)
    forward = min(3.4, distance * 0.85) * max(0, math.cos(angle)) ** 3
    down = 0.9 * dz
    yaw = math.degrees(angle) * 1.6
    if free < 6 and distance > free + 1 and abs(angle) < 1.1:
        h, w = depth.shape
        band = depth[h//3:2*h//3]
        left, right = np.percentile(band[:, :w//3], 20), np.percentile(band[:, -w//3:], 20)
        steer = 1 if right >= left else -1
        yaw = steer * 42
        if max(left, right) * settings.depth_max / 255 < 5:
            down = -1.2
    correction = np.clip(np.asarray(residual).reshape(3), -1, 1)
    velocity = np.array([forward, np.clip(down, -1.3, 1.3), np.clip(yaw, -42, 42)])
    velocity += correction * [1.0, 0.8, 20.0]
    velocity[0] = min(velocity[0], max(0, (free - 1.1) * 0.85))
    return np.clip(velocity, [0, -LIMITS[1], -LIMITS[2]], LIMITS).astype(np.float32)


class VelocityEnv:
    """Expose the same observations as AirSimEnv, with physical velocity actions."""
    def __init__(self, env, max_steps=None):
        self.env = env
        self.scene = env.scene
        self.airgym = env.airgym
        self.observation_space = env.observation_space
        self.action_space = spaces.Box(-1.0, 1.0, shape=(3,), dtype=np.float32)
        self.max_steps = max_steps
        self.use_lidar = False

    def reset(self, route, start_yaw):
        self.obs = self.env.reset(route=route, start_yaw=start_yaw)
        self.reset_error = self.env.reset_error
        self.limit = self.max_steps or budget(route)
        self.steps = 0
        self.previous = np.zeros(3)
        self.distance = self.airgym.distance_to_goal(self.env.goal)
        self.baseline = self._collision_stamp()
        if self.use_lidar or invalid_planar(self.obs[0][-1]):
            if not self.use_lidar:
                print("Uniform 1 m depth buffer, switching to forward LiDAR projection", flush=True)
            self.use_lidar = True
            self.obs[0][:] = lidar_depth(self.airgym)
        self._check_depth(self.obs[0][-1])
        return self.obs

    def _collision_stamp(self):
        return self.airgym.client.simGetCollisionInfo(vehicle_name=self.airgym.vehicle).time_stamp

    @staticmethod
    def _check_depth(depth):
        if not np.isfinite(depth).all() or not np.any(depth > 0):
            raise RuntimeError("Missing or invalid AirSim depth image")

    def step(self, action):
        velocity = np.asarray(action, dtype=np.float32)
        if velocity.shape != (3,) or not np.isfinite(velocity).all():
            raise ValueError(f"Bad velocity command: {action}")
        forward, down, yaw = map(float, velocity)
        self.airgym.client.moveByVelocityBodyFrameAsync(
            forward, 0.0, down, PERIOD, drivetrain=airsim.DrivetrainType.MaxDegreeOfFreedom,
            yaw_mode=airsim.YawMode(is_rate=True, yaw_or_rate=yaw),
            vehicle_name=self.airgym.vehicle).join()
        self.steps += 1
        # Reject empty camera responses instead of silently recycling the last image.
        self.airgym.last_depth = None
        depth = lidar_depth(self.airgym) if self.use_lidar else self.airgym.read_depth()
        if depth is None:
            raise RuntimeError("Missing AirSim depth response")
        if not self.use_lidar and invalid_planar(depth):
            self.use_lidar = True
            depth = lidar_depth(self.airgym)
        self._check_depth(depth)
        state = self.env._inform()
        position = self.airgym.drone_pos()
        distance = self.airgym.distance_to_goal(self.env.goal, position)
        if not np.isfinite(state).all() or not math.isfinite(distance):
            raise RuntimeError("Non-finite AirSim state")
        self.obs = [np.concatenate((self.obs[0][1:], depth[None])), state]
        stamp = self._collision_stamp()
        collided = stamp > 0 and stamp != self.baseline
        progress = self.distance - distance
        self.distance = distance
        close = max(0, 1 - clearance(depth) / 3)
        smooth = float(np.square((velocity - self.previous) / LIMITS).sum())
        self.previous = velocity.copy()
        reward = 2 * progress - 0.03 - 0.6 * close - 0.04 * smooth
        outcome = None
        if collided:
            outcome = "collision"
            reward -= 100
        elif self.scene.out_of_bounds(position):
            outcome = "out_of_bounds"
            reward -= 100
        elif distance <= self.scene.arrive_radius:
            outcome = "success"
            reward += 100
        elif self.steps >= self.limit:
            outcome = "timeout"
            reward -= 30
        info = dict(dist=distance, collided=collided, outcome=outcome, position=position.tolist(),
                    success=outcome == "success", steps=self.steps, yaw_error=abs(float(state[7])) * 180)
        return self.obs, float(reward), outcome is not None, info
