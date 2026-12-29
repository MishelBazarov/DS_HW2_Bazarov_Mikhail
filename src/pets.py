"""Данные, модели и воспроизводимый протокол обучения."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "oxford-iiit-pet"
RUNS = ROOT / "runs"
SIZE = 96
SPLIT_SEED = 2027
SEEDS = (42, 137, 281)
WIDTHS = (16, 32, 64, 96)
CLASS_COUNT = 37
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def select_device(name="auto"):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def official_records(split):
    rows = (DATA / "annotations" / f"{split}.txt").read_text().splitlines()
    records = [
        (parts[0], int(parts[1]) - 1)
        for row in rows
        if (parts := row.split()) and not row.startswith("#")
    ]
    assert len({name for name, _ in records}) == len(records)
    return records


def rgb_image(name):
    with Image.open(DATA / "images" / f"{name}.jpg") as im:
        return np.asarray(
            im.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR)
        )


def foreground_mask(name):
    with Image.open(DATA / "annotations" / "trimaps" / f"{name}.png") as im:
        return np.asarray(im.resize((SIZE, SIZE), Image.Resampling.NEAREST)) != 2


@dataclass
class Pool:
    names: list[str]
    labels: np.ndarray
    pixels: torch.Tensor

    def take(self, indices):
        return Pool(
            [self.names[i] for i in indices], self.labels[indices], self.pixels[indices]
        )


def load_pool(split):
    records = official_records(split)
    names = [name for name, _ in records]
    labels = np.asarray([label for _, label in records], dtype=np.int64)
    cache = ROOT / "data" / "cache" / f"{split}-{SIZE}.npy"
    if cache.exists():
        images = np.load(cache, allow_pickle=False)
    else:
        images = np.stack([rgb_image(name) for name in names])
        cache.parent.mkdir(parents=True, exist_ok=True)
        temporary = cache.with_suffix(".tmp.npy")
        np.save(temporary, images, allow_pickle=False)
        temporary.replace(cache)
    assert images.shape == (len(names), SIZE, SIZE, 3) and images.dtype == np.uint8
    return Pool(
        names, labels, torch.from_numpy(images).permute(0, 3, 1, 2).contiguous()
    )


def partition(pool):
    train_idx, val_idx = train_test_split(
        np.arange(len(pool.labels)),
        test_size=0.2,
        random_state=SPLIT_SEED,
        stratify=pool.labels,
    )
    train, val = pool.take(train_idx), pool.take(val_idx)
    assert not set(train.names) & set(val.names)
    return train, val


def class_names(pool):
    mapping = {}
    for name, label in zip(pool.names, pool.labels):
        breed = name.rsplit("_", 1)[0].replace("_", " ")
        if label in mapping:
            assert breed == mapping[label]
        mapping[label] = breed
    return [mapping[i] for i in range(CLASS_COUNT)]


def subset_indices(labels, fraction, seed):
    if fraction == 1:
        return np.arange(len(labels))
    rng = np.random.default_rng(seed)
    target = round(len(labels) * fraction)
    groups = [
        rng.permutation(np.flatnonzero(labels == label)) for label in range(CLASS_COUNT)
    ]
    exact = np.asarray([len(group) * fraction for group in groups])
    quotas = np.floor(exact).astype(int)
    quotas[np.argsort(-(exact - quotas), kind="stable")[: target - quotas.sum()]] += 1
    return np.concatenate([group[:n] for group, n in zip(groups, quotas)])


class ScratchCNN(nn.Module):
    def __init__(self):
        super().__init__()
        incoming = (3, *WIDTHS[:-1])
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
                    nn.BatchNorm2d(c_out),
                    nn.ReLU(),
                    nn.AvgPool2d(2),
                )
                for c_in, c_out in zip(incoming, WIDTHS)
            ]
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(WIDTHS[-1], CLASS_COUNT)

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return self.head(self.pool(x).flatten(1))


def make_model(kind, *, pretrained):
    if kind == "cnn":
        return ScratchCNN()
    import timm

    model = timm.create_model(
        "resnet18.tv_in1k",
        pretrained=pretrained,
        num_classes=CLASS_COUNT,
        pretrained_cfg_overlay={"hf_hub_id": None},
    )
    for param in model.parameters():
        param.requires_grad_(False)
    for param in model.fc.parameters():
        param.requires_grad_(True)
    if kind == "finetune":
        for param in model.layer4.parameters():
            param.requires_grad_(True)
    return model


def training_mode(model, kind):
    model.train()
    if kind != "cnn":
        for module in model.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()


def parameters_for_training(model, kind):
    if kind == "finetune":
        return [
            {"params": model.layer4.parameters(), "lr": 0.0007},
            {"params": model.fc.parameters(), "lr": 0.003},
        ]
    return [{"params": [p for p in model.parameters() if p.requires_grad], "lr": 0.003}]


def normalization(device):
    return tuple(
        torch.tensor(values, device=device)[None, :, None, None]
        for values in (MEAN, STD)
    )


def normalize(x, mean_std):
    mean, std = mean_std
    return (x - mean) / std


def augment(x, level, *, rng, foreground=None):
    if level == "none":
        return x
    n = len(x)
    if level == "broken":
        x = torch.where(foreground, 0.5, x)

    # Per-image rotation, translation, scale and optional horizontal reflection.
    angle = rng.uniform(-12, 12, n) * np.pi / 180
    scale = rng.uniform(0.82, 1.0, n)
    flip = rng.choice([-1.0, 1.0], n)
    sine, cosine = np.sin(angle) * scale, np.cos(angle) * scale
    matrix = np.zeros((n, 2, 3), dtype=np.float32)
    matrix[:, 0, 0], matrix[:, 0, 1] = flip * cosine, -sine
    matrix[:, 1, 0], matrix[:, 1, 1] = flip * sine, cosine
    matrix[:, :, 2] = rng.uniform(-0.09, 0.09, (n, 2))
    theta = torch.from_numpy(matrix).to(x.device)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="reflection", align_corners=False)

    if level in {"color", "mixup"}:
        # Brightness and contrast have independent gains. RGB rotation controls hue.
        gains = torch.tensor(
            rng.uniform(0.8, 1.2, (n, 2)), dtype=x.dtype, device=x.device
        )
        contrast, brightness = (
            gains[:, 0, None, None, None],
            gains[:, 1, None, None, None],
        )
        center = x.mean((1, 2, 3), keepdim=True)
        x = ((x - center) * contrast + center) * brightness
        angle = rng.uniform(-0.22, 0.22, n)
        cosine, sine = np.cos(angle)[:, None, None], np.sin(angle)[:, None, None]
        gray = np.full((3, 3), 1 / 3)
        skew = np.asarray([[0, -1, 1], [1, 0, -1], [-1, 1, 0]]) / np.sqrt(3)
        matrices = gray + cosine * (np.eye(3) - gray) + sine * skew
        matrices = torch.tensor(matrices, dtype=x.dtype, device=x.device)
        x = torch.bmm(matrices, x.flatten(2)).reshape_as(x)
    return x.clamp(0, 1)
