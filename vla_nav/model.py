"""An action policy with spatial sensor encoders and a language-conditioned fusion head."""

from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .sensors import LIDAR_RANGE, MODALITIES


STOP = 10
NO_PREVIOUS_ACTION = 11
CHANNELS = {"rgb": 3, "depth": 1, "lidar": 2, "infrared": 1}


def prepare_observation(arrays, meta, modalities, size, *, dropped=(), rgb_gain=1.0):
    tensors = {}
    mask = torch.zeros(len(MODALITIES))
    age = torch.zeros(len(MODALITIES))
    for name in modalities:
        index = MODALITIES.index(name)
        if name not in arrays or not meta["valid"].get(name, False) or name in dropped:
            tensors[name] = torch.zeros(CHANNELS[name], size, size)
            continue
        data = arrays[name]
        resize = cv2.INTER_NEAREST if name in ("depth", "lidar") else cv2.INTER_AREA
        data = cv2.resize(data, (size, size), interpolation=resize).astype(np.float32)
        if name == "rgb":
            data = np.clip(data * rgb_gain / 255.0, 0, 1).transpose(2, 0, 1)
        elif name == "lidar":
            data = np.stack((np.clip(data / LIDAR_RANGE, 0, 1), data > 0))
        elif name == "depth":
            data = np.clip(np.nan_to_num(data, nan=0, posinf=50, neginf=0), 0, 50)[None] / 50
        else:
            data = data[None] / 255
        tensors[name] = torch.from_numpy(np.ascontiguousarray(data))
        mask[index] = 1
        age[index] = min(abs(meta.get("offset_ms", {}).get(name, 0)) / 1000, 1.0)
    return tensors, mask, age


def encode_text(text, tokenizer=None, context_size=128):
    if tokenizer is not None:
        item = tokenizer(text, max_length=context_size, truncation=True,
                         padding="max_length", return_tensors="pt")
        return item["input_ids"][0], item["attention_mask"][0]
    # UTF-8 bytes support both Chinese and English without fitting a vocabulary to test tasks.
    values = [1] + [byte + 2 for byte in text.encode("utf-8")[:context_size - 1]]
    ids = torch.zeros(context_size, dtype=torch.long)
    mask = torch.zeros_like(ids)
    ids[:len(values)] = torch.tensor(values)
    mask[:len(values)] = 1
    return ids, mask


def _sensor_encoder(channels, features):
    return nn.Sequential(
        nn.Conv2d(channels, 24, 5, stride=2, padding=2), nn.ReLU(),
        nn.Conv2d(24, 48, 3, stride=2, padding=1), nn.ReLU(),
        nn.Conv2d(48, 64, 3, stride=2, padding=1), nn.ReLU(),
        nn.AdaptiveAvgPool2d((3, 3)), nn.Flatten(), nn.Linear(64 * 9, features), nn.LayerNorm(features),
    )


class FlightPolicy(nn.Module):
    def __init__(self, modalities, size=96, backbone=None, fusion="gated"):
        super().__init__()
        self.modalities = tuple(modalities)
        self.size = size
        self.fusion = fusion
        self.backbone_path = str(Path(backbone).resolve()) if backbone else None
        self.backbone = None
        self.tokenizer = None
        self.context_size = 128
        width = 96
        if backbone:
            from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizerFast

            self.backbone = CLIPModel.from_pretrained(self.backbone_path, local_files_only=True)
            self.backbone.requires_grad_(False).eval()
            self.tokenizer = CLIPTokenizerFast.from_pretrained(self.backbone_path, local_files_only=True)
            self.context_size = self.backbone.config.text_config.max_position_embeddings
            self.clip_size = self.backbone.config.vision_config.image_size
            processor = CLIPImageProcessor.from_pretrained(self.backbone_path, local_files_only=True)
            self.register_buffer("clip_mean", torch.tensor(processor.image_mean).view(1, 3, 1, 1),
                                 persistent=False)
            self.register_buffer("clip_std", torch.tensor(processor.image_std).view(1, 3, 1, 1),
                                 persistent=False)
            self.clip_rgb = nn.Linear(self.backbone.config.projection_dim, width) if "rgb" in modalities else None
            self.clip_text = nn.Linear(self.backbone.config.projection_dim, width)
        else:
            self.embedding = nn.Embedding(258, 48, padding_idx=0)
            self.language = nn.GRU(48, width, batch_first=True)
        self.sensors = nn.ModuleDict({m: _sensor_encoder(CHANNELS[m], width) for m in self.modalities
                                      if m != "rgb" or self.backbone is None})
        self.previous = nn.Embedding(NO_PREVIOUS_ACTION + 1, 16)
        if fusion == "gated":
            self.gate = nn.Linear(width * 2 + 1, 1)
        self.head = nn.Sequential(
            nn.Linear((1 + len(self.modalities)) * width + 16 + 2 * len(MODALITIES), 256),
            nn.LayerNorm(256), nn.GELU(), nn.Linear(256, STOP + 1),
        )

    def tokenize(self, text):
        return encode_text(text, self.tokenizer, self.context_size)

    def train(self, mode=True):
        super().train(mode)
        if self.backbone is not None:
            self.backbone.eval()
        return self

    def forward(self, images, mask, age, tokens, token_mask, previous):
        if self.backbone is None:
            sequence, _ = self.language(self.embedding(tokens))
            batch_index = torch.arange(tokens.size(0), device=tokens.device)
            text = sequence[batch_index, token_mask.sum(dim=1) - 1]
        else:
            with torch.no_grad():
                features = self.backbone.get_text_features(input_ids=tokens, attention_mask=token_mask)
                rgb = None
                if "rgb" in self.modalities:
                    rgb = F.interpolate(images["rgb"], size=(self.clip_size, self.clip_size),
                                        mode="bicubic", align_corners=False)
                    rgb = self.backbone.get_image_features((rgb - self.clip_mean) / self.clip_std)
            text = self.clip_text(features)
        features = [text, self.previous(previous), mask, age]
        for name in self.modalities:
            i = MODALITIES.index(name)
            sensor = self.sensors[name](images[name]) if name in self.sensors else self.clip_rgb(rgb)
            weight = mask[:, i:i + 1]
            if self.fusion == "gated":
                weight = weight * torch.sigmoid(self.gate(torch.cat((sensor, text, age[:, i:i + 1]), dim=-1)))
            features.append(sensor * weight)
        return self.head(torch.cat(features, dim=-1))

    def checkpoint(self, language):
        return {
            "version": 1, "modalities": self.modalities, "image_size": self.size,
            "backbone": self.backbone_path, "fusion": self.fusion, "language": language,
            "weights": {k: v for k, v in self.state_dict().items() if not k.startswith("backbone.")},
        }

    @classmethod
    def restore(cls, path, device, backbone_override=None):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint["version"] != 1:
            raise ValueError("不支持的 VLA 权重版本")
        model = cls(checkpoint["modalities"], checkpoint["image_size"],
                    backbone_override or checkpoint["backbone"], checkpoint["fusion"])
        missing, unexpected = model.load_state_dict(checkpoint["weights"], strict=False)
        if unexpected or any(not key.startswith("backbone.") for key in missing):
            raise ValueError(f"VLA 权重不匹配: missing={missing}, unexpected={unexpected}")
        return model.to(device).eval(), checkpoint
