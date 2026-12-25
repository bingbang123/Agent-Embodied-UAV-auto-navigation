"""Load collected flight samples for behavior cloning."""

from pathlib import Path

import numpy as np
from torch.utils.data import Dataset

from vla_nav.model import prepare_observation
from vla_nav.tasks import read_json, route_key


class FlightDataset(Dataset):
    def __init__(self, roots, split, modalities, size, encode, blank_language=False,
                 include_failures=False):
        self.samples = []
        self.task_keys = set()
        self.maps = set()
        self.modalities, self.size = modalities, size
        for root in roots:
            config = Path(root) / "config.json"
            if config.exists() and read_json(config).get("dataset_version") == 2:
                raise ValueError(f"{root} 使用连续速度标签，当前 VLA 分类头只支持离散动作")
            for path in sorted(Path(root).glob("episodes/*/episode.json")):
                ep = read_json(path)
                if ep["task"]["split"] != split or ep.get("outcome") in ("invalid_reset", "invalid_start"):
                    continue
                if not ep["success"] and not include_failures:
                    continue
                route = ep["route"]
                scene = ep["task"]["scene"]
                self.maps.add(scene)
                self.task_keys.add(route_key(scene, route["start"], route["goal"]))
                if "group" in ep["task"]:
                    self.task_keys.add("group:" + ep["task"]["group"])
                tokens, token_mask = encode("" if blank_language else ep["task"]["instruction"])
                for frame in ep["frames"]:
                    if any(frame["valid"].get(m, False) for m in modalities):
                        self.samples.append((path.parent / frame["file"], frame, tokens, token_mask))
        if not self.samples:
            raise ValueError(f"{split} 下没有带动作且所选模态有效的样本")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, frame, tokens, token_mask = self.samples[index]
        with np.load(path, allow_pickle=False) as arrays:
            images, mask, age = prepare_observation(arrays, frame, self.modalities, self.size)
        return images, mask, age, tokens, token_mask, frame["previous_action"], frame["action"]
