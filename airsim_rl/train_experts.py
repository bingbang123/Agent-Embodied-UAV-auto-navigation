"""Schedule independent SAC policies and fixed-route validation, one simulator per GPU."""
import argparse
import concurrent.futures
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
import zipfile

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "results" / "experts_20261221"
BASE = ROOT / "results" / "AirSimEnv-v42" / "SAC"
GPUS = (4, 5, 1, 0)
ROUND_STEPS = 20000
MAX_ROUNDS = 5
VALIDATION_SIZE = 100
REQUIRED = 91


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    pending.replace(path)


def prepare():
    from settings_folder import settings
    from gym_airsim.envs.aerovla_scene import AeroVLAScene
    from gym_airsim.envs.aerovla_training import AeroVLACurriculum
    from vla_nav.tasks import route_key

    registry = read(Path(settings.aerovla_registry))["maps"]
    original = read(BASE / "run12/curriculum.json")["scenes"]
    first = ["NordicHarbour", "BrushifyUrban", "Carla_Town01", "Japanese_Street"]
    names = first + sorted(set(registry) - set(first))
    for index, name in enumerate(names):
        directory = OUTPUT / name
        directory.mkdir(exist_ok=True)
        if (directory / "plan.json").exists():
            continue
        scene = AeroVLAScene(name, split="train")
        training = sorted(scene.routes, key=AeroVLACurriculum.route_difficulty)
        seen = {route_key(name, r["start"], r["goal"]) for r in training}
        eligible = []
        for route in AeroVLAScene(name, split="all").routes:
            start, goal = route["start"], route["goal"]
            key = route_key(name, start, goal)
            if key in seen or scene.out_of_bounds(start) or scene.out_of_bounds(goal):
                continue
            if math.dist(start, goal) <= scene.arrive_radius or not math.isfinite(route["start_yaw"]):
                continue
            eligible.append(route)
            seen.add(key)
        seed = 20261221 + index
        validation = random.Random(seed).sample(eligible, VALIDATION_SIZE)
        source = "run12/models/actor_model_47999.pt" if name in original else "run13/models/actor_model_299999.pt"
        if not zipfile.is_zipfile(BASE / source):
            raise ValueError(source)
        save(directory / "plan.json", dict(scene=name, seed=seed, source=str(BASE / source),
             training=training, validation=validation, required=REQUIRED, max_steps=scene.max_steps,
             arrive_radius=scene.arrive_radius, round_steps=ROUND_STEPS, max_rounds=MAX_ROUNDS))
    save(OUTPUT / "maps.json", names)
    return names


class ExpertEnv:
    def __init__(self, env, plan, offset, seed):
        self.env = env
        self.observation_space = env.observation_space
        self.action_space = env.action_space
        self.routes = plan["training"]
        self.rng = random.Random(seed)
        self.steps = offset
        self.stage = -1
        self.pending = []

    def reset(self):
        # Open all training routes by halfway through the first round, even on hard maps.
        stage = sum(self.steps >= threshold for threshold in (2000, 5000, 10000))
        if stage != self.stage:
            self.stage = stage
            self.pending.clear()
        if not self.pending:
            self.pending = self.routes[:math.ceil(len(self.routes) * (stage + 1) / 4)]
            self.rng.shuffle(self.pending)
        route = self.pending.pop()
        return self.env.reset(route=route, start_yaw=route["start_yaw"])

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        self.steps += 1
        info["stage"] = self.stage
        return obs, reward, done, info


def validate(env, plan, checkpoint, folder):
    from vla_nav.simulation import load_teacher, teacher_action, start_episode

    model = load_teacher(checkpoint, "cuda:0")
    path = folder / "validation.json"
    records = read(path) if path.exists() else []
    for route in plan["validation"][len(records):]:
        for _ in range(3):
            obs, _, distance, outcome = start_episode(env, route, route["start_yaw"], 1.0)
            if outcome is None:
                break
        steps = 0
        while outcome is None:
            action = teacher_action(model, obs, "cuda:0")
            obs, _, done, info = env.step(action)
            steps += 1
            distance = info["dist"]
            if done:
                outcome = "collision" if info["collided"] else info["outcome"]
        records.append(dict(route=route["name"], outcome=outcome, steps=steps, distance=distance))
        save(path, records)
    successes = sum(r["outcome"] == "success" for r in records)
    save(folder / "score.json", dict(checkpoint=str(checkpoint), successes=successes,
         attempts=len(records), passed=successes >= plan["required"]))


def checkpoint_in(folder):
    candidates = []
    for path in folder.glob("attempt*/models/actor_model_*.pt"):
        index = path.stem.split("_")[-1]
        if index.isdigit() and zipfile.is_zipfile(path):
            offset = read(path.parents[1] / "config.json")["offset"]
            candidates.append((offset + int(index) + 1, path))
    return max(candidates, default=(0, None))


def worker(name, number, gpu):
    import torch
    from msgpackrpc.error import TimeoutError as RPCTimeout
    from SAC import sac
    from gym_airsim.envs.aerovla_scene import AeroVLAScene
    from gym_airsim.envs.aerovla_training import AeroVLASimulator

    directory = OUTPUT / name
    plan = read(directory / "plan.json")
    folder = directory / f"round{number}"
    offset, checkpoint = checkpoint_in(folder)
    if checkpoint is None:
        checkpoint = plan["source"] if number == 1 else read(directory / "best.json")["checkpoint"]
    attempt = folder / f"attempt{len(list(folder.glob('attempt*'))) + 1}"
    attempt.mkdir()
    seed = plan["seed"] + number * ROUND_STEPS + offset
    options = dict(seed=seed, total_steps=ROUND_STEPS - offset, replay_size=20000,
                   batch_size=256, lr=0.0002 / math.sqrt(number), start_steps=-1,
                   update_after=2000, update_every=64, save_freq=2000, resume=str(checkpoint))
    # On display :100 Vulkan enumerates llvmpipe between CUDA devices 0 and 1.
    adapter = gpu + 1 if gpu else 0
    save(attempt / "config.json", dict(offset=offset, gpu=gpu, graphics_adapter=adapter,
                                      port=41560 + gpu, options=options))
    scene = AeroVLAScene(name, split="train")
    with AeroVLASimulator(attempt, port=41560 + gpu, display=":100", graphics_adapter=adapter, seed=seed) as sim:
        sim.activate(scene)
        # CARLA may accept state requests before the renderer serves its first image.
        if name.startswith("Carla_"):
            for attempt_index in range(4):
                try:
                    sim.env.airgym.read_depth()
                    break
                except RPCTimeout:
                    if attempt_index == 3:
                        raise
                    print("Waiting for CARLA depth camera", flush=True)
        if offset < ROUND_STEPS:
            env = ExpertEnv(sim.env, plan, (number - 1) * ROUND_STEPS + offset, seed)
            sac(device=torch.device("cuda:0"), env=env, run_dir=attempt, **options)
        completed, checkpoint = checkpoint_in(folder)
        if completed != ROUND_STEPS:
            raise RuntimeError(f"Incomplete training checkpoint at {completed}")
        save(directory / "status.json", dict(state="validating", round=number, gpu=gpu))
        validate(sim.env, plan, checkpoint, folder)


def run_round(name, number, gpu):
    directory = OUTPUT / name
    folder = directory / f"round{number}"
    folder.mkdir(exist_ok=True)
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(gpu),
               CUDA_LAUNCH_BLOCKING="1", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
    for retry in range(4):
        if (folder / "score.json").exists():
            break
        with (folder / "train.log").open("a") as log:
            command = [sys.executable, "-u", __file__, "--worker", name, str(number), str(gpu)]
            with subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT) as proc:
                save(directory / "status.json", dict(state="training", round=number, gpu=gpu,
                                                      pid=proc.pid, retry=retry))
                print(f"{name} round={number} GPU={gpu} pid={proc.pid} retry={retry}", flush=True)
                code = proc.wait()
        if code == 0:
            break
        time.sleep(10)
    if not (folder / "score.json").exists():
        save(directory / "status.json", dict(state="failed", round=number, log=str(folder / "train.log")))
        return
    score = read(folder / "score.json")
    best = directory / "best.json"
    if not best.exists() or score["successes"] > read(best)["successes"]:
        save(best, score)
    state = "passed" if score["passed"] else "queued" if number < MAX_ROUNDS else "below_target"
    save(directory / "status.json", dict(state=state, round=number, **score))


def supervise():
    OUTPUT.mkdir(exist_ok=True)
    with (OUTPUT / "supervisor.pid").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        lock.seek(0)
        lock.truncate()
        lock.write(str(os.getpid()))
        lock.flush()
        names = prepare()
        for name in names:
            status = OUTPUT / name / "status.json"
            if not status.exists():
                save(status, dict(state="queued", round=0))
        with concurrent.futures.ThreadPoolExecutor(len(GPUS)) as pool:
            for number in range(1, MAX_ROUNDS + 1):
                available = list(GPUS)
                running = {}
                for name in names:
                    directory = OUTPUT / name
                    status = read(directory / "status.json")
                    if status["state"] in ("passed", "below_target"):
                        continue
                    if status["state"] == "failed" and status["round"] != number:
                        continue
                    if status["round"] > number or (status["round"] == number and status["state"] == "queued"):
                        continue
                    if not available:
                        done, _ = concurrent.futures.wait(running, return_when=concurrent.futures.FIRST_COMPLETED)
                        for job in done:
                            job.result()
                            available.append(running.pop(job))
                    gpu = available.pop(0)
                    running[pool.submit(run_round, name, number, gpu)] = gpu
                for job in running:
                    job.result()
                results = {name: read(OUTPUT / name / "status.json") for name in names}
                save(OUTPUT / "summary.json", results)
                if all(row["state"] != "queued" for row in results.values()):
                    break


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", nargs=3)
    args = parser.parse_args()
    if args.worker:
        def stop(signum, frame):
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM, stop)
        name, number, gpu = args.worker
        worker(name, int(number), int(gpu))
    else:
        supervise()
