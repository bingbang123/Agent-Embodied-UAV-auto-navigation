"""Command line entry for AirSim VLA collection, training, and evaluation."""

import argparse
from pathlib import Path
import signal

from .sensors import MODALITIES
from .tasks import SPLITS, load_tasks, resolve_tasks


def positive(value):
    integer = int(value)
    if integer < 1:
        raise argparse.ArgumentTypeError("必须为正整数")
    return integer


def port(value):
    integer = int(value)
    if not 1024 <= integer <= 65535:
        raise argparse.ArgumentTypeError("端口范围为 1024–65535")
    return integer


def simulator_options(parser):
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="新建输出目录")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--scene-port", type=port, default=41553)
    parser.add_argument("--scene-display", help="X11 显示，例如 :100")
    parser.add_argument("--scene-gpu", type=int, help="Unreal Vulkan 设备编号")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--repeats", type=positive, default=1)
    parser.add_argument("--max-steps", type=positive, help="覆盖每回合地图步数上限，用于固定评估预算")
    parser.add_argument("--max-skew-ms", type=float, default=120)
    parser.add_argument("--reset-tolerance", type=float, default=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check-tasks", help="离线检查目标、路线和数据划分")
    check.add_argument("--tasks", type=Path, required=True)

    collect = commands.add_parser("collect", help="用已有 SAC 权重在 AirSim 采集示范")
    simulator_options(collect)
    collect.add_argument("--teacher", type=Path, required=True, help="可信的本地 SAC 权重")
    collect.add_argument("--splits", nargs="+", choices=("train", "val"), default=["train", "val"])
    collect.add_argument("--keep-failures", action="store_true", help="同时保存失败轨迹的观测数据")

    train = commands.add_parser("train", help="行为克隆并报告验证集动作指标")
    train.add_argument("--dataset", type=Path, nargs="+", required=True)
    train.add_argument("--out", type=Path, required=True)
    train.add_argument("--modalities", nargs="+", choices=MODALITIES, default=["rgb", "depth", "lidar"])
    train.add_argument("--language", choices=("aligned", "blank"), default="aligned")
    train.add_argument("--fusion", choices=("concat", "gated"), default="gated")
    train.add_argument("--backbone", type=Path, help="可选本地 Hugging Face CLIP 权重目录")
    train.add_argument("--image-size", type=positive, default=96)
    train.add_argument("--epochs", type=positive, default=15)
    train.add_argument("--batch-size", type=positive, default=32)
    train.add_argument("--workers", type=int, default=0)
    train.add_argument("--lr", type=float, default=3e-4)
    train.add_argument("--modality-dropout", type=float, default=0.1)
    train.add_argument("--balance-actions", action="store_true")
    train.add_argument("--include-failures", action="store_true")
    train.add_argument("--allow-no-stop", action="store_true", help="仅用于采集和训练链路诊断")
    train.add_argument("--device", default="cuda:0")
    train.add_argument("--seed", type=int, default=1)

    evaluate = commands.add_parser("evaluate", help="在固定任务上闭环评价 VLA 或 SAC")
    simulator_options(evaluate)
    weights = evaluate.add_mutually_exclusive_group(required=True)
    weights.add_argument("--model", type=Path, help="VLA 的 best.pt 或 last.pt")
    weights.add_argument("--teacher", type=Path, help="可信的本地 SAC 权重")
    evaluate.add_argument("--backbone", type=Path, help="替换 VLA 权重记录的本地 CLIP 路径")
    evaluate.add_argument("--split", choices=SPLITS, default="test")
    evaluate.add_argument("--language", choices=("aligned", "blank", "shuffled"))
    evaluate.add_argument("--drop-modalities", nargs="+", choices=MODALITIES, default=[])
    evaluate.add_argument("--rgb-gain", type=float, default=1.0)
    args = parser.parse_args()
    if args.command == "check-tasks":
        try:
            resolved = resolve_tasks(load_tasks(args.tasks))
        except (ValueError, KeyError, OSError) as error:
            parser.error(str(error))
        for split in SPLITS:
            names = [entry[0]["scene"] for entry in resolved if entry[0]["split"] == split]
            print(f"{split}: {len(names)} 个任务，{len(set(names))} 张地图")
        return
    if args.command == "train":
        if (not 0 <= args.modality_dropout <= 1 or args.workers < 0 or args.lr <= 0
                or len(args.modalities) != len(set(args.modalities))):
            parser.error("检查学习率、模态重复、worker 数和模态 dropout 范围")
        from training.runner import train as handler
    else:
        if not args.max_skew_ms > 0 or not args.reset_tolerance > 0:
            parser.error("传感器时间差阈值和复位容差必须为正数")
        if args.command == "collect":
            from collection.runner import collect as handler
        else:
            from evaluation.runner import evaluate as handler

            if not 0 <= args.rgb_gain <= 1:
                parser.error("--rgb-gain 范围为 0–1")
            if args.teacher and (args.language or args.drop_modalities or args.rgb_gain != 1 or args.backbone):
                parser.error("语言和传感器消融选项适用于 VLA 权重")

        def stop(signum, frame):
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, stop)
    try:
        handler(args)
    except (ValueError, KeyError, OSError) as error:
        parser.error(str(error))
    except KeyboardInterrupt:
        raise SystemExit(130)


if __name__ == "__main__":
    main()
