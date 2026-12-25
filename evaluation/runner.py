"""Score closed-loop AirSim navigation for VLA and SAC policies."""

from collections import Counter, defaultdict
import math
import time

import numpy as np
import torch

from vla_nav.model import FlightPolicy, NO_PREVIOUS_ACTION, STOP, prepare_observation
from vla_nav.sensors import capture
from vla_nav.simulation import (
    append_rollout, create_simulator, initialize_run, iter_episodes, load_teacher,
    start_episode, teacher_action, teacher_env,
)
from vla_nav.tasks import load_tasks, resolve_tasks, route_key, write_json


def _student_action(model, device, arrays, meta, tokens, previous, dropped, rgb_gain):
    images, mask, age = prepare_observation(arrays, meta, model.modalities, model.size,
                                           dropped=dropped, rgb_gain=rgb_gain)
    with torch.inference_mode():
        logits = model({k: v.unsqueeze(0).to(device) for k, v in images.items()},
                       mask.unsqueeze(0).to(device), age.unsqueeze(0).to(device),
                       *tokens, torch.tensor([previous], device=device))
        return int(logits.argmax(dim=-1).item())


def _eval_instructions(selected, mode):
    if mode != "shuffled":
        return {task["id"]: task["instruction"] if mode == "aligned" else ""
                for task, _, _, _ in selected}
    groups = defaultdict(list)
    for task, _, route, yaw in selected:
        groups[(task["scene"], tuple(route["start"]), yaw)].append((task, tuple(route["goal"])))
    shuffled = {}
    for group in groups.values():
        texts = [task["instruction"] for task, _ in group]
        goals = [goal for _, goal in group]
        if len(set(goals)) != len(goals) or len(set(texts)) != len(texts) or len(group) < 2:
            raise ValueError("shuffled 要求每组同场景、同起点、同朝向至少有两个不同指令与不同目标")
        for (task, _), text in zip(group, texts[1:] + texts[:1]):
            shuffled[task["id"]] = text
    return shuffled


def _summarize(records):
    valid = [r for r in records if r["outcome"] not in ("invalid_reset", "invalid_start")]
    count = len(valid)
    latencies = [x for row in valid for x in row["policy_latency_ms"]]
    return {
        "attempts": len(records), "valid_episodes": count, "outcomes": dict(Counter(r["outcome"] for r in records)),
        "success_rate": sum(r["success"] for r in valid) / count if count else None,
        "oracle_success_rate": sum(r["oracle_success"] for r in valid) / count if count else None,
        "collision_rate": sum(r["outcome"] == "collision" for r in valid) / count if count else None,
        "mean_final_distance_m": sum(r["final_distance_m"] for r in valid) / count if count else None,
        "mean_path_length_m": sum(r["path_length_m"] for r in valid) / count if count else None,
        "policy_latency_p95_ms": float(np.percentile(latencies, 95)) if latencies else None,
    }


def evaluate(args):
    selected = [r for r in resolve_tasks(load_tasks(args.tasks)) if r[0]["split"] == args.split]
    if not selected:
        raise ValueError(f"没有 {args.split} 评估任务")
    device = torch.device(args.device)
    student = None
    if args.model:
        student, checkpoint = FlightPolicy.restore(args.model, device, args.backbone)
        mode = args.language or checkpoint["language"]
        training_maps = checkpoint.get("data_maps")
        locked = checkpoint.get("data_splits", {})
        forbidden = set(locked.get("train", []))
        if args.split == "test":
            forbidden.update(locked.get("val", []))
        for task, scene, route, _ in selected:
            if (route_key(scene.name, route["start"], route["goal"]) in forbidden
                    or "group:" + task.get("group", "") in forbidden):
                raise ValueError(f"评估任务 {task['id']} 与模型已使用的航线或任务组重复")
        instructions = _eval_instructions(selected, mode)
        teacher = None
    else:
        teacher = load_teacher(args.teacher, device)
        mode = "goal_position"
        training_maps = None
        instructions = {r[0]["id"]: None for r in selected}
    initialize_run(args, selected, "evaluate", teacher)
    metrics = []
    with create_simulator(args, selected) as simulator:
        for task, scene, route, yaw, repeat in iter_episodes(selected, args.repeats):
            simulator.activate(scene)
            env = teacher_env(simulator.env, teacher, args.max_steps)
            obs, position, dist, outcome = start_episode(env, route, yaw, args.reset_tolerance)
            previous, lidar_stamp = NO_PREVIOUS_ACTION, None
            length, best_dist, steps, latencies = 0.0, dist, 0, []
            if student:
                tokens = tuple(t.unsqueeze(0).to(device) for t in student.tokenize(instructions[task["id"]]))
            while outcome is None:
                start = time.perf_counter()
                if student:
                    arrays, meta = capture(env.airgym, student.modalities, args.max_skew_ms, lidar_stamp)
                    lidar_stamp = meta["timestamps_ns"].get("lidar")
                    action = _student_action(student, device, arrays, meta, tokens, previous,
                                             args.drop_modalities, args.rgb_gain)
                else:
                    action = teacher_action(teacher, obs, device)
                latencies.append((time.perf_counter() - start) * 1000)
                if action == STOP:
                    stop_position = env.airgym.drone_pos().tolist()
                    env.airgym.client.hoverAsync(vehicle_name=env.airgym.vehicle)
                    length += math.dist(position, stop_position)
                    dist = math.dist(stop_position, route["goal"])
                    best_dist = min(best_dist, dist)
                    outcome = "success" if dist <= scene.arrive_radius else "wrong_stop"
                    break
                if student is None:
                    obs, _, done, info = env.step(action)
                else:
                    obs, _, done, info = env.step(action, terminate_on_arrival=False)
                steps += 1
                previous = action
                dist = info["dist"]
                best_dist = min(best_dist, dist)
                length += math.dist(position, info["position"])
                position = info["position"]
                if done:
                    outcome = "collision" if info["collided"] else info["outcome"]
            record = {"task_id": task["id"], "scene": scene.name, "route": route["name"],
                      "repeat": repeat, "instruction_used": instructions[task["id"]],
                      "outcome": outcome, "success": outcome == "success",
                      "oracle_success": best_dist <= scene.arrive_radius, "final_distance_m": dist,
                      "best_distance_m": best_dist, "path_length_m": length, "steps": steps,
                      "reset_error_m": env.reset_error, "policy_latency_ms": latencies}
            metrics.append(record)
            append_rollout(args.out / "rollouts.jsonl", record)
            print(f"{task['id']}#{repeat}: {outcome} steps={steps} distance={dist:.2f}m", flush=True)
            maps = {m: _summarize([r for r in metrics if r["scene"] == m])
                    for m in sorted({r["scene"] for r in metrics})}
            if training_maps is not None:
                for name, values in maps.items():
                    if name in training_maps["train"]:
                        values["map_split"] = "train_map"
                    elif name in training_maps["val"]:
                        values["map_split"] = "validation_map"
                    else:
                        values["map_split"] = "unseen_map"
            rates = [m["success_rate"] for m in maps.values() if m["success_rate"] is not None]
            write_json(args.out / "summary.json",
                       {"policy": "vla" if student else "sac", "language": mode,
                        "stop_rule": "predicted_stop" if student else "automatic_goal_arrival",
                        "all": _summarize(metrics), "by_map": maps,
                        "map_macro_success_rate": sum(rates) / len(rates) if rates else None})
