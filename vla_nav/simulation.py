"""Shared simulator setup, episode bookkeeping, and SAC teacher loading."""

import json
import math
import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from ._rl_imports import add_rl_import_path
from .model import NO_PREVIOUS_ACTION, STOP
from .sensors import configure_sensors
from .tasks import write_json

add_rl_import_path()

from gym_airsim.envs.aerovla_training import AeroVLASimulator
from gym_airsim.envs.airlearningclient import ACTION_NAMES
from settings_folder import settings


def load_teacher(path, device):
    import SAC

    class SACUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module == "__main__" and name in ("SACActorCritic", "Actor", "Qfunc", "CNNAttention", "Flatten"):
                return getattr(SAC, name)
            return super().find_class(module, name)

    # Legacy SAC.py checkpoints pickle the complete model under __main__.
    pickle_module = SimpleNamespace(__name__="sac_pickle", Unpickler=SACUnpickler, load=pickle.load)
    checkpoint = torch.load(path, map_location="cpu", pickle_module=pickle_module, weights_only=False)
    if checkpoint.get("format") == "velocity_sac_v1":
        actor = SAC.Actor((settings.obs_stack_frames, settings.obs_depth_size, settings.obs_depth_size),
                          3, 512, torch.nn.ReLU, act_limit=1.0, sattn=True)
        actor.load_state_dict(checkpoint["actor"])
        actor.velocity_scene = checkpoint["scene"]
        return actor.to(device).eval()
    return checkpoint["model"].to(device).eval()


def teacher_env(env, teacher, max_steps):
    if hasattr(teacher, "velocity_scene"):
        from velocity_nav import VelocityEnv
        return VelocityEnv(env, max_steps)
    return env


def teacher_action(teacher, observation, device):
    tensors = [torch.as_tensor(arr, device=device, dtype=torch.float32).unsqueeze(0)
               for arr in observation]
    if hasattr(teacher, "velocity_scene"):
        from velocity_nav import command
        with torch.inference_mode():
            residual, _ = teacher(tensors, deterministic=True, with_logprob=False)
        return command(observation, residual[0].cpu().numpy()).tolist()
    action = int(np.asarray(teacher.act(tensors, deterministic=True)).item())
    if action not in ACTION_NAMES:
        raise ValueError(f"SAC 输出了无效离散动作: {action}")
    return action


def initialize_run(args, selected, mode, teacher=None):
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / "tasks.json",
               [{**task, "resolved_start": route["start"], "resolved_goal": route["goal"],
                 "resolved_yaw_rad": yaw} for task, _, route, yaw in selected])
    config = {k: str(v.resolve()) if isinstance(v, Path) else v for k, v in vars(args).items()
              if k != "handler"}
    config["mode"] = mode
    config["dataset_version"] = 1
    config["action_names"] = {**ACTION_NAMES, STOP: "stop"}
    config["action_duration_s"] = settings.action_duration
    config["brake_duration_s"] = settings.act_brake_duration
    if hasattr(teacher, "velocity_scene"):
        from velocity_nav import COMMANDS, PERIOD
        config.update(dataset_version=2, teacher_scene=teacher.velocity_scene,
                      action_names=list(COMMANDS), action_duration_s=PERIOD, brake_duration_s=0,
                      stop_token=STOP, initial_token=NO_PREVIOUS_ACTION)
    write_json(args.out / "config.json", config)


def append_rollout(path, row):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def create_simulator(args, selected):
    if settings.control_mode == "moveByVelocity":
        raise ValueError("VLA 流程需要当前 SAC 的十维离散动作接口")
    if any(scene.ip not in ("127.0.0.1", "localhost") for _, scene, _, _ in selected):
        raise ValueError("请在注册表中为这些场景配置本地 AirSim 地址")
    if args.max_steps is not None:
        for _, scene, _, _ in selected:
            scene.max_steps = args.max_steps
    return AeroVLASimulator(args.out, port=args.scene_port, display=args.scene_display,
                           graphics_adapter=args.scene_gpu, seed=args.seed, configure_sensors=configure_sensors)


def start_episode(env, route, yaw, tolerance):
    observation = env.reset(route, start_yaw=yaw)
    position = env.airgym.drone_pos().tolist()
    distance = math.dist(position, route["goal"])
    if not math.isfinite(env.reset_error) or env.reset_error > tolerance:
        return observation, position, distance, "invalid_reset"
    if distance <= env.scene.arrive_radius:
        return observation, position, distance, "invalid_start"
    return observation, position, distance, None


def iter_episodes(selected, repeats):
    ordered = sorted(selected, key=lambda entry: entry[0]["scene"])
    for item in ordered:
        for repeat in range(repeats):
            yield (*item, repeat)
