"""Collect immutable episode records from a SAC teacher."""

import math
from pathlib import Path
import tempfile

import numpy as np
import torch

from vla_nav.model import NO_PREVIOUS_ACTION, STOP
from vla_nav.sensors import MODALITIES, capture
from vla_nav.simulation import (
    append_rollout, create_simulator, initialize_run, iter_episodes, load_teacher,
    start_episode, teacher_action, teacher_env,
)
from vla_nav.tasks import load_tasks, resolve_tasks, write_json


def collect(args):
    selected = [r for r in resolve_tasks(load_tasks(args.tasks)) if r[0]["split"] in args.splits]
    if not selected:
        raise ValueError("没有符合所选划分的采集任务")
    device = torch.device(args.device)
    teacher = load_teacher(args.teacher, device)
    initialize_run(args, selected, "collect", teacher)
    (args.out / "episodes").mkdir()
    with create_simulator(args, selected) as simulator:
        for task, scene, route, yaw, repeat in iter_episodes(selected, args.repeats):
            simulator.activate(scene)
            env = teacher_env(simulator.env, teacher, args.max_steps)
            episode_id = f"{task['id']}__{repeat:03d}"
            obs, position, dist, outcome = start_episode(env, route, yaw, args.reset_tolerance)
            previous, lidar_stamp = NO_PREVIOUS_ACTION, None
            frames, distance_travelled, steps = [], 0.0, 0
            with tempfile.TemporaryDirectory(dir=args.out, prefix=".episode-") as work:
                staging = Path(work) / "frames"
                staging.mkdir()
                while outcome is None:
                    arrays, meta = capture(env.airgym, MODALITIES, args.max_skew_ms, lidar_stamp)
                    lidar_stamp = meta["timestamps_ns"].get("lidar")
                    action = teacher_action(teacher, obs, device)
                    obs, reward, done, info = env.step(action)
                    if done:
                        outcome = "collision" if info["collided"] else info["outcome"]
                    dist = info["dist"]
                    steps += 1
                    distance_travelled += math.dist(position, info["position"])
                    position = info["position"]
                    meta.update(action=action, previous_action=previous, reward=reward,
                                outcome=outcome, distance_after_m=dist)
                    _save_frame(staging, frames, arrays, meta)
                    previous = action
                success = outcome == "success"
                if success:
                    arrays, meta = capture(env.airgym, MODALITIES, args.max_skew_ms, lidar_stamp)
                    meta.update(action=STOP, previous_action=previous, outcome="success")
                    _save_frame(staging, frames, arrays, meta)
                # A frame with all sensors invalid is retained for quality auditing, but never trained on.
                summary = {"episode_id": episode_id, "task": task, "route": route, "repeat": repeat,
                           "outcome": outcome, "success": success, "steps": steps,
                           "final_distance_m": dist, "path_length_m": distance_travelled,
                           "reset_error_m": env.reset_error,
                           "valid_frames": {m: sum(frame["valid"].get(m, False) for frame in frames)
                                            for m in MODALITIES}, "frames_total": len(frames)}
                if frames and (success or args.keep_failures):
                    write_json(staging / "episode.json", {**summary, "frames": frames})
                    staging.rename(args.out / "episodes" / episode_id)
            append_rollout(args.out / "rollouts.jsonl", summary)
            print(f"{episode_id}: {outcome} steps={steps} distance={dist:.2f}m", flush=True)


def _save_frame(path, frames, arrays, meta):
    name = f"{len(frames):06d}.npz"
    np.savez_compressed(path / name, **arrays)
    frames.append({**meta, "file": name})
