"""Behavior cloning and held-out validation for the multimodal flight policy."""

import random

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from vla_nav.model import FlightPolicy, STOP
from vla_nav.tasks import write_json
from .dataset import FlightDataset


def run_epoch(model, loader, device, optimizer=None, dropout=0, class_weights=None):
    model.train(optimizer is not None)
    total_loss = correct = count = 0
    confusion = torch.zeros(STOP + 1, STOP + 1, dtype=torch.long)
    with torch.set_grad_enabled(optimizer is not None):
        for images, mask, age, ids, text_mask, previous, actions in loader:
            images = {k: v.to(device) for k, v in images.items()}
            mask, age, ids, text_mask, previous, actions = (
                x.to(device) for x in (mask, age, ids, text_mask, previous, actions))
            if optimizer is not None and dropout:
                keep = (torch.rand_like(mask) >= dropout) * mask
                mask = torch.where(keep.sum(1, keepdim=True) > 0, keep, mask)
                age = age * mask
            logits = model(images, mask, age, ids, text_mask, previous)
            loss = F.cross_entropy(logits, actions, weight=class_weights)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5)
                optimizer.step()
            predictions = logits.detach().argmax(dim=-1)
            confusion += torch.bincount((actions * (STOP + 1) + predictions).cpu(),
                                        minlength=(STOP + 1) ** 2).reshape_as(confusion)
            count += len(actions)
            correct += (predictions == actions).sum().item()
            total_loss += loss.item() * len(actions)
    labels = confusion.sum(dim=1)
    balanced = (confusion.diag()[labels > 0] / labels[labels > 0]).mean().item()
    return {"samples": count, "loss": total_loss / count, "accuracy": correct / count,
            "balanced_accuracy": balanced, "confusion": confusion.tolist()}


def train(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    model = FlightPolicy(args.modalities, args.image_size, args.backbone, args.fusion).to(device)
    data = {
        split: FlightDataset(args.dataset, split, args.modalities, args.image_size, model.tokenize,
                             args.language == "blank", args.include_failures and split == "train")
        for split in ("train", "val")
    }
    if data["train"].task_keys & data["val"].task_keys:
        raise ValueError("训练与验证数据包含重复航线或任务组，请按航线分割")
    train_labels = torch.bincount(torch.tensor([item[1]["action"] for item in data["train"].samples]),
                                  minlength=STOP + 1)
    if train_labels[STOP] == 0 and not args.allow_no_stop:
        raise ValueError("训练集无 STOP 标注，请先采集到达成功的轨迹")
    loaders = {split: DataLoader(ds, batch_size=args.batch_size, shuffle=split == "train",
                                 num_workers=args.workers) for split, ds in data.items()}
    weights = train_labels.clamp_min(1).float().rsqrt().to(device) if args.balance_actions else None
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr)
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / "config.json",
               {"datasets": [str(p.resolve()) for p in args.dataset], "train_action_counts": train_labels.tolist(),
                "modalities": args.modalities, "image_size": args.image_size, "backbone": model.backbone_path,
                "language": args.language, "fusion": args.fusion, "seed": args.seed, "epochs": args.epochs,
                "batch_size": args.batch_size, "learning_rate": args.lr, "device": args.device,
                "modality_dropout": args.modality_dropout, "balance_actions": args.balance_actions,
                "include_failed_demos": args.include_failures})
    history = []
    best = -1.0
    for epoch in range(1, args.epochs + 1):
        training = run_epoch(model, loaders["train"], device, optimizer, args.modality_dropout, weights)
        validation = run_epoch(model, loaders["val"], device)
        history.append({"epoch": epoch, "train": training, "val": validation})
        write_json(args.out / "metrics.json", history)
        ckpt = model.checkpoint(args.language)
        ckpt["epoch"] = epoch
        ckpt["data_splits"] = {"train": sorted(data["train"].task_keys), "val": sorted(data["val"].task_keys)}
        ckpt["data_maps"] = {split: sorted(dataset.maps) for split, dataset in data.items()}
        names = ["last.pt"]
        if validation["balanced_accuracy"] > best:
            best = validation["balanced_accuracy"]
            names.append("best.pt")
        for name in names:
            target = args.out / name
            pending = target.with_suffix(".tmp")
            torch.save(ckpt, pending)
            pending.replace(target)
        print(f"epoch {epoch} train_loss={training['loss']:.4f} "
              f"val_acc={validation['accuracy']:.2%} val_balanced={validation['balanced_accuracy']:.2%}",
              flush=True)
