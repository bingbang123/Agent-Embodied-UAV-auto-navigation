"""训练进度快照：一条命令看清"跑到哪、学得怎么样"。

用法:
    python tools_status.py                 # 看最近一次后台训练
    python tools_status.py <run目录>        # 指定 run, 如 results/AirSimEnv-v42/SAC/run5
"""

import datetime
import glob
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(ROOT, "logs_bg")
RESULTS = os.path.join(ROOT, "results", "AirSimEnv-v42", "SAC")

sys.path.insert(0, ROOT)
from tools_read_events import parse  # noqa: E402


def human(seconds):
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return "%d:%02d:%02d" % (h, m, s)


def pid_state(pid):
    try:
        os.kill(int(pid), 0)
    except Exception:
        return None
    try:
        with open("/proc/%d/stat" % int(pid)) as f:
            parts = f.read().split()
        start_ticks = int(parts[21])
        with open("/proc/uptime") as f:
            uptime = float(f.read().split()[0])
        hz = os.sysconf("SC_CLK_TCK")
        return uptime - start_ticks / hz
    except Exception:
        return 0.0


def latest_run():
    runs = [d for d in glob.glob(os.path.join(RESULTS, "run*")) if os.path.isdir(d)]
    return max(runs, key=os.path.getmtime) if runs else None


def read_series(run, name):
    pats = os.path.join(run, "logs", name, "*", "events.out.tfevents.*")
    files = glob.glob(pats)
    if not files:
        return []
    rows = []
    for f in files:
        rows.extend(parse(f))
    rows.sort()
    return rows


def velocity_status(root):
    def load(path):
        with open(path, encoding="utf-8") as file:
            return json.load(file)

    with open(os.path.join(root, "supervisor.pid")) as file:
        pid = file.read().strip()
    elapsed = pid_state(pid)
    print(f"连续控制 SAC  调度 PID {pid}  " +
          (f"运行 {human(elapsed)}" if elapsed is not None else "已停止"))
    total = passed = 0
    names = load(os.path.join(root, "maps.json"))
    print("地图                     状态          GPU   轮次    累计步数    课程   更新次数   最佳验证")
    for name in names:
        folder = os.path.join(root, name)
        status = load(os.path.join(folder, "status.json"))
        state = status["state"]
        number = status.get("round", 0)
        gpu = "-"
        worker_path = os.path.join(folder, "worker.json")
        if os.path.exists(worker_path):
            worker = load(worker_path)
            if pid_state(worker["pid"]) is not None:
                gpu = worker["gpu"]
                if worker["round"] > number:
                    number = worker["round"]
                    state = "starting"
        best_path = os.path.join(folder, "best.json")
        score = "-"
        if os.path.exists(best_path):
            best = load(best_path)
            score = f"{best['outcomes'].get('success', 0)}/{best['attempts']}"
        steps = status.get("steps", 0)
        stage = ("18m", "40m", "75m", "80%", "100%")[status["stage"]] if "stage" in status else "-"
        updates = status.get("loss", {}).get("updates", 0 if state == "training" else "-")
        total += steps
        passed += state == "passed"
        print(f"{name:23} {state:12} {gpu:>3} {number:>6} {steps:>10} {stage:>7} {updates:>10}   {score}")
    print(f"累计 {total:,} 步（按完整回合），达标 {passed}/{len(names)}")


def main():
    experts = os.path.join(ROOT, "results", "velocity_experts")
    if len(sys.argv) == 1 and os.path.isfile(os.path.join(experts, "maps.json")):
        return velocity_status(experts)
    print("=" * 58)

    # ---------- 进程 ----------
    pid_file = os.path.join(LOG_DIR, "sac.pid")
    pid = None
    if os.path.isfile(pid_file):
        pid = open(pid_file).read().strip()
    elapsed = pid_state(pid) if pid else None
    if elapsed is None:
        print("训练进程: 未运行")
    else:
        print("训练进程: 运行中  PID=%s  已运行 %s" % (pid, human(elapsed)))

    # ---------- 进度条 ----------
    log_file = None
    latest = os.path.join(LOG_DIR, "latest.log")
    if os.path.isfile(latest):
        log_file = open(latest).read().strip()
    if log_file and os.path.isfile(log_file):
        text = open(log_file, "rb").read().decode("utf-8", "ignore")
        seg = [s for s in text.replace("\r", "\n").split("\n") if s.strip()]
        bar = None
        for line in reversed(seg):
            if re.search(r"\d+/\d+ \[", line):
                bar = line
                break
        m = re.search(r"(\d+)/(\d+) \[([\d:]+)<([\d:]+),\s*([\d.]+)(it/s|s/it)", bar or "")
        print("日志文件: %s" % log_file)
        if m:
            cur, tot, used, eta, rate, unit = m.groups()
            pct = 100.0 * int(cur) / max(1, int(tot))
            speed = ("%.2f 步/秒" % (1.0 / float(rate)) if unit == "s/it"
                     else "%.2f 步/秒" % float(rate))
            print("进度    : %s/%s 步  (%.2f%%)  已用 %s  剩余 %s  速度 %s"
                  % (cur, tot, pct, used, eta, speed))
        else:
            print("进度    : (还没开始)")

    # ---------- checkpoint ----------
    run = sys.argv[1] if len(sys.argv) > 1 else latest_run()
    if run:
        models = glob.glob(os.path.join(run, "models", "*.pt"))
        if models:
            newest = max(models, key=os.path.getmtime)
            mt = datetime.datetime.fromtimestamp(os.path.getmtime(newest))
            print("最新模型: %s  (保存于 %s)" % (os.path.basename(newest),
                                            mt.strftime("%m-%d %H:%M")))

    # ---------- 学习效果 ----------
    if run:
        sr = read_series(run, "success_rate")
        rw = read_series(run, "mean_episode_reward")
        ln = read_series(run, "mean_episode_length")
        if sr:
            print("-" * 58)
            print("run     : %s" % os.path.basename(run))
            print("episode : %d" % len(sr))
            vals = [v for _, _, v in sr]
            print("成功率  : %.2f  (峰值 %.2f)" % (vals[-1], max(vals)))
            if rw:
                r = [v for _, _, v in rw]
                print("平均回报: %.2f  (最好 %.2f)" % (r[-1], max(r)))
            if ln:
                l = [v for _, _, v in ln]
                print("平均步长: %.1f  (最长 %.1f)" % (l[-1], max(l)))
            # 最近 200 集的走势
            if len(sr) >= 200:
                tail = sr[-200:]
                print("近 200 集成功率: %.2f -> %.2f"
                      % (tail[0][2], tail[-1][2]))
    print("=" * 58)


if __name__ == "__main__":
    main()
