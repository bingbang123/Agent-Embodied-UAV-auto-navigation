"""Sensor configuration and time-aligned AirSim observations for the dataset."""

import math
import time

import numpy as np


MODALITIES = ("rgb", "depth", "lidar", "infrared")
LIDAR_NAME = "VlaLidar"
LIDAR_RANGE = 50.0
LIDAR_ELEVATION = (-30.0, 15.0)
LIDAR_IMAGE_SHAPE = (32, 128)


def configure_sensors(config, scene):
    vehicle = config["Vehicles"][scene.vehicle]
    captures = vehicle["Cameras"][scene.nav_camera].setdefault("CaptureSettings", [])
    depth = next((c for c in captures if c.get("ImageType") == 1), {})
    for image_type in (0, 1, 7):
        if not any(c.get("ImageType") == image_type for c in captures):
            captures.append({"ImageType": image_type, "Width": depth.get("Width", 160),
                             "Height": depth.get("Height", 120),
                             "FOV_Degrees": depth.get("FOV_Degrees", 90)})
    vehicle.setdefault("Sensors", {})[LIDAR_NAME] = {
        "SensorType": 6, "Enabled": True, "NumberOfChannels": 32,
        "Range": LIDAR_RANGE, "PointsPerSecond": 100000, "RotationsPerSecond": 10,
        "HorizontalFOVStart": -180, "HorizontalFOVEnd": 180,
        "VerticalFOVLower": LIDAR_ELEVATION[0], "VerticalFOVUpper": LIDAR_ELEVATION[1],
        "DataFrame": "SensorLocalFrame", "DrawDebugPoints": False,
        "X": 0, "Y": 0, "Z": -0.3, "Roll": 0, "Pitch": 0, "Yaw": 0,
    }


def lidar_range_image(points):
    image = np.full(LIDAR_IMAGE_SHAPE, np.inf, dtype=np.float32)
    if len(points):
        xyz = points.T
        dist = np.linalg.norm(points, axis=1)
        azimuth = np.arctan2(xyz[1], xyz[0])
        elevation = np.degrees(np.arctan2(-xyz[2], np.hypot(xyz[0], xyz[1])))
        lower, upper = LIDAR_ELEVATION
        valid = (dist > 0) & (dist <= LIDAR_RANGE + 0.01) & (elevation >= lower - .01) & (elevation <= upper + .01)
        h, w = image.shape
        row = np.clip(((upper - elevation[valid]) / (upper - lower) * h).astype(int), 0, h - 1)
        col = ((azimuth[valid] + math.pi) / (2 * math.pi) * w).astype(int) % w
        np.minimum.at(image, (row, col), dist[valid])
    image[~np.isfinite(image)] = 0
    return image


def _pose(position, rotation):
    return {"position": [position.x_val, position.y_val, position.z_val],
            "quaternion_wxyz": [rotation.w_val, rotation.x_val, rotation.y_val, rotation.z_val]}


def capture(airgym, modalities, max_skew_ms, previous_lidar_stamp=None):
    import airsim
    import cv2

    start = time.perf_counter()
    client, vehicle = airgym.client, airgym.vehicle
    kinds = {"rgb": airsim.ImageType.Scene, "depth": airsim.ImageType.DepthPlanar,
             "infrared": airsim.ImageType.Infrared}
    cameras = [m for m in modalities if m in kinds]
    requests = [airsim.ImageRequest(airgym.camera, kinds[m], m == "depth", m != "depth")
                for m in cameras]
    images = client.simGetImages(requests, vehicle_name=vehicle) if requests else []
    if len(images) != len(cameras):
        raise RuntimeError("AirSim 未为每个相机请求返回响应")
    arrays, stamps, poses = {}, {}, {}
    for name, image in zip(cameras, images):
        stamps[name] = int(image.time_stamp)
        if not image.width or not image.height:
            continue
        if name == "depth":
            depth = np.asarray(image.image_data_float, dtype=np.float32)
            if (depth.size == image.height * image.width and np.any(np.isfinite(depth) & (depth > 0))
                    and not np.all(depth == 1.0)):
                arrays[name] = depth.reshape(image.height, image.width)
        else:
            code = cv2.IMREAD_COLOR if name == "rgb" else cv2.IMREAD_GRAYSCALE
            raw = np.frombuffer(image.image_data_uint8, np.uint8)
            decoded = cv2.imdecode(raw, code) if raw.size else None
            if decoded is not None:
                arrays[name] = decoded[:, :, ::-1].copy() if name == "rgb" else decoded
        poses[name] = _pose(image.camera_position, image.camera_orientation)

    if "lidar" in modalities:
        scan = client.getLidarData(lidar_name=LIDAR_NAME, vehicle_name=vehicle)
        stamps["lidar"] = int(scan.time_stamp)
        points = np.asarray(scan.point_cloud, dtype=np.float32).reshape(-1, 3)
        points = points[np.isfinite(points).all(axis=1)]
        arrays["lidar_points"] = points
        ranges = lidar_range_image(points)
        if np.any(ranges):
            arrays["lidar"] = ranges
        poses["lidar"] = _pose(scan.pose.position, scan.pose.orientation)

    state = client.getMultirotorState(vehicle_name=vehicle)
    k = state.kinematics_estimated
    pose = _pose(k.position, k.orientation)
    reference = next((stamps[m] for m in ("rgb", "depth", "infrared")
                      if m in arrays and stamps[m] > 0), int(state.timestamp))
    ages = {name: (reference - stamp) / 1e6 for name, stamp in stamps.items() if stamp > 0}
    valid = {name: name in arrays and name in ages and abs(ages[name]) <= max_skew_ms
             for name in modalities}
    valid["lidar"] = valid.get("lidar", False) and stamps.get("lidar") != previous_lidar_stamp
    meta = {"timestamps_ns": stamps, "reference_ns": reference, "offset_ms": ages,
            "valid": valid, "sensor_poses": poses, "state_ns": int(state.timestamp),
            "pose": pose, "velocity": [k.linear_velocity.x_val, k.linear_velocity.y_val, k.linear_velocity.z_val],
            "capture_ms": (time.perf_counter() - start) * 1000}
    return arrays, meta
