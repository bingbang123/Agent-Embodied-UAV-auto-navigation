"""One independent residual SAC policy per AirSim scene, with resumable training and evaluation."""
import argparse
from collections import Counter
import fcntl
import json
import math
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
OLD = ROOT / "results/experts_20261221"
OUTPUT = ROOT / "results/velocity_experts"
ROUND = 20000
ROUNDS = 5
GPUS = (1, 0, 4, 5)


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def prepare():
    from gym_airsim.envs.aerovla_scene import AeroVLAScene
    from gym_airsim.envs.aerovla_training import AeroVLACurriculum
    from vla_nav.tasks import route_key

    names = read(OLD / "maps.json")
    first = ["London_Street", "BrushifyUrban", "Carla_Town01", "NordicHarbour"]
    order = first + [name for name in names if name not in first]
    for name in order:
        folder = OUTPUT / name
        folder.mkdir(exist_ok=True)
        if (folder / "plan.json").exists():
            continue
        old = read(OLD / name / "plan.json")
        scene = AeroVLAScene(name, split="all")
        def key(route):
            return route_key(name, route["start"], route["goal"])
        excluded = set(map(key, old["validation"]))
        training = {key(r): r for r in old["training"]}
        assert len(excluded) == 100 and not training.keys() & excluded
        extra = {}
        for route in scene.routes:
            k = key(route)
            if k in training or k in excluded:
                continue
            if any(scene.out_of_bounds(route[p]) for p in ("start", "goal")):
                continue
            if math.dist(route["start"], route["goal"]) > scene.arrive_radius and math.isfinite(route["start_yaw"]):
                extra[k] = route
        rng = random.Random(old["seed"])
        test_keys = rng.sample(sorted(extra), 20)
        test = [extra.pop(k) for k in test_keys]
        training.update(extra)
        routes = sorted(training.values(), key=AeroVLACurriculum.route_difficulty)
        save(folder / "plan.json", dict(scene=name, source=old["source"], seed=old["seed"],
             training=routes, validation=old["validation"], test=test, clock_speed=2,
             radius=scene.arrive_radius, round_steps=ROUND, rounds=ROUNDS))
        save(folder / "status.json", dict(state="queued", steps=0))
    save(OUTPUT / "maps.json", order)
    return order


def sample_route(routes, stage):
    # Short local goals are used only during training. Keep exposure to full routes at every stage.
    import numpy as np
    if np.random.rand() < 0.15:
        return routes[np.random.randint(len(routes))], False
    count = math.ceil(len(routes) * (0.25, 0.4, 0.6, 0.8, 1.0)[stage])
    route = routes[np.random.randint(count)]
    if stage < 3:
        length = (18, 40, 75)[stage]
        start, goal = np.array(route["start"]), np.array(route["goal"])
        distance = np.linalg.norm(goal - start)
        if distance > length:
            local = start + (goal - start) * (length / distance)
            route = dict(route, goal=local.tolist(), path=length, name=route["name"] + f"_local{length}")
    return route, True


def rollout(env, agent, route, progress=None):
    import numpy as np
    training = progress is not None
    for _ in range(3):
        obs = env.reset(route=route, start_yaw=route["start_yaw"])
        if math.isfinite(env.reset_error) and env.reset_error <= 1 and env.distance > env.scene.arrive_radius:
            break
    else:
        return dict(route=route["name"], outcome="invalid_reset", steps=0)
    previous = env.airgym.drone_pos()
    total_reward = length = 0.0
    best = env.distance
    while True:
        residual, velocity = agent.act(obs, deterministic=not training)
        next_obs, reward, done, info = env.step(velocity)
        total_reward += reward
        best = min(best, info["dist"])
        length += math.dist(previous, info["position"])
        previous = info["position"]
        if training:
            agent.replay.store(obs, residual, reward, next_obs, done)
            progress["steps"] += 1
            if agent.replay.size >= 256 and progress["steps"] % 4 == 0:
                progress["loss"] = agent.update()
        obs = next_obs
        if done:
            break
    return dict(route=route["name"], outcome=info["outcome"], steps=env.steps,
                reset_error=env.reset_error, length=length, distance=info["dist"],
                best_distance=best, yaw_error=info["yaw_error"], reward=total_reward,
                sr5_aligned=info["dist"] <= 5 and info["yaw_error"] <= 15 and not info["collided"])


def train(env, agent, plan, folder, number, progress):
    target = number * ROUND
    snapshot = folder / "resume.pt"
    log = folder / "episodes.jsonl"
    # Drop only uncommitted rows after an interrupted worker resumes an earlier checkpoint.
    if log.exists():
        with log.open("rb+") as output:
            output.truncate(progress["log_bytes"])
    saved = progress["steps"]
    while progress["steps"] < target:
        stage = progress["stage"]
        route, primary = sample_route(plan["training"], stage)
        row = rollout(env, agent, route, progress)
        row.update(stage=stage, primary=primary, total_steps=progress["steps"], goal=route["goal"])
        with log.open("ab") as output:
            output.write((json.dumps(row, allow_nan=False) + "\n").encode())
            progress["log_bytes"] = output.tell()
        if row["outcome"] == "invalid_reset":
            progress["bad_resets"] += 1
            if progress["bad_resets"] >= 5:
                raise RuntimeError("Five consecutive invalid resets")
            continue
        progress["bad_resets"] = 0
        progress["episodes"] += 1
        if primary:
            window = progress["window"]
            window.append(int(row["outcome"] == "success"))
            del window[:-50]
            if stage < 4 and len(window) >= 30 and sum(window) / len(window) >= (0.85, 0.8, 0.8, 0.8)[stage]:
                progress["stage"] += 1
                window.clear()
        save(folder / "status.json", dict(progress, state="training", round=number,
             gpu=os.environ["CUDA_VISIBLE_DEVICES"], last_outcome=row["outcome"]))
        if progress["steps"] - saved >= 2000 or progress["steps"] >= target:
            agent.save(snapshot, progress)
            saved = progress["steps"]
            agent.export(folder / "latest.pt", plan["scene"], saved)
            print(f"Saved step {saved}, stage {progress['stage']}, updates {agent.updates}", flush=True)


def evaluate(env, agent, plan, folder, number, steps):
    records_path = folder / f"validation_{number}.json"
    records = read(records_path) if records_path.exists() else []
    for i, route in enumerate(plan["validation"]):
        if i >= len(records):
            row = rollout(env, agent, route)
            records.append(row)
            save(records_path, records)
        if i == 19 and number < ROUNDS and sum(r["outcome"] == "success" for r in records[:20]) < 12:
            break
    counts = Counter(r["outcome"] for r in records)
    score = dict(round=number, steps=steps, outcomes=dict(counts), attempts=len(records),
                 success_rate=counts["success"] / len(records), passed=counts["success"] > 90,
                 screen_successes=sum(r["outcome"] == "success" for r in records[:20]))
    # Rank full evaluations ahead of screening-only scores; use a common subset otherwise.
    best_path = folder / "best.json"
    def rank(row):
        return (row["attempts"] == 100, row["success_rate"])
    if not best_path.exists() or rank(score) > rank(read(best_path)):
        agent.export(folder / "best.pt", plan["scene"], steps)
        save(best_path, score)
    agent.export(folder / f"round_{number}.pt", plan["scene"], steps)
    state = "passed" if score["passed"] else "below_target" if number == ROUNDS else "queued"
    save(folder / "status.json", dict(score, state=state))
    save(folder / f"score_{number}.json", score)


def worker(name, number, gpu):
    import torch
    import numpy as np
    from gym_airsim.envs.aerovla_scene import AeroVLAScene
    from gym_airsim.envs.aerovla_training import AeroVLASimulator
    from velocity_nav import VelocityEnv
    from velocity_sac import VelocitySAC

    folder = OUTPUT / name
    plan = read(folder / "plan.json")
    seed = plan["seed"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    scene = AeroVLAScene(name, split="train")
    def configure(config, scene):
        from vla_nav.sensors import configure_sensors
        configure_sensors(config, scene)
        config["ClockSpeed"] = plan["clock_speed"]
    # The :100 Vulkan list places llvmpipe between CUDA 0 and 1.
    adapter = gpu + 1 if gpu else 0
    with AeroVLASimulator(folder, port=41570 + gpu, display=":100", graphics_adapter=adapter,
                          seed=seed, configure_sensors=configure) as sim:
        sim.activate(scene, launch_index=time.time_ns())
        env = VelocityEnv(sim.env)
        snapshot = folder / "resume.pt"
        agent = VelocitySAC(env, torch.device("cuda:0"), None if snapshot.exists() else plan["source"])
        if snapshot.exists():
            progress = agent.restore(snapshot)
        else:
            progress = dict(steps=0, stage=0, episodes=0, bad_resets=0, window=[], log_bytes=0)
        if not (number - 1) * ROUND <= progress["steps"] < (number + 1) * ROUND:
            raise RuntimeError("Checkpoint does not match scheduled round")
        print(f"Start {name} GPU {gpu} step {progress['steps']} replay {agent.replay.size}", flush=True)
        train(env, agent, plan, folder, number, progress)
        save(folder / "status.json", dict(state="validating", round=number, steps=progress["steps"], gpu=gpu))
        evaluate(env, agent, plan, folder, number, progress["steps"])


def supervise():
    from collections import deque
    OUTPUT.mkdir(exist_ok=True)
    with (OUTPUT / "supervisor.pid").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        lock.seek(0)
        lock.truncate()
        lock.write(str(os.getpid()))
        lock.flush()
        names = prepare()
        queue = deque()
        for name in names:
            folder = OUTPUT / name
            scores = [read(f) for f in sorted(folder.glob("score_*.json"))]
            if len(scores) < ROUNDS and not any(s["passed"] for s in scores):
                queue.append((name, len(scores) + 1, 0))
        running = {}
        stopping = False
        def stop(signum, frame):
            nonlocal stopping
            stopping = True
        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        try:
            while (queue or running) and not stopping:
                for gpu in GPUS:
                    if gpu in running:
                        process, name, number, retry = running[gpu]
                        code = process.poll()
                        if code is None:
                            continue
                        del running[gpu]
                        folder = OUTPUT / name
                        score = folder / f"score_{number}.json"
                        if score.exists():
                            if number < ROUNDS and not read(score)["passed"]:
                                queue.append((name, number + 1, 0))
                        elif retry < 3:
                            queue.appendleft((name, number, retry + 1))
                        else:
                            save(folder / "status.json", dict(state="failed", round=number, code=code))
                        print(f"Exit {name} round={number} code={code}", flush=True)
                    if queue and not stopping:
                        name, number, retry = queue.popleft()
                        folder = OUTPUT / name
                        env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(gpu),
                                   OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
                        cmd = [sys.executable, "-u", __file__, "--worker", name, str(number), str(gpu)]
                        with (folder / "train.log").open("a") as stream:
                            process = subprocess.Popen(cmd, env=env, stdout=stream, stderr=subprocess.STDOUT)
                        running[gpu] = process, name, number, retry
                        save(folder / "worker.json", dict(round=number, pid=process.pid, gpu=gpu, retry=retry))
                        print(f"Start {name} round={number} gpu={gpu} pid={process.pid} retry={retry}", flush=True)
                time.sleep(2)
        finally:
            for process, *_ in running.values():
                process.terminate()
            for process, *_ in running.values():
                process.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", nargs=3)
    args = parser.parse_args()
    if args.worker:
        def interrupt(signum, frame):
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM, interrupt)
        scene_name, round_number, device_id = args.worker
        worker(scene_name, int(round_number), int(device_id))
    else:
        supervise()
