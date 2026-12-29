"""Финальная проверка фиксированных чекпоинтов на официальном test."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from io import BytesIO

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter
from sklearn.metrics import confusion_matrix, f1_score
from torch.nn import functional as F

from pets import (
    CLASS_COUNT,
    ROOT,
    RUNS,
    SIZE,
    foreground_mask,
    load_pool,
    make_model,
    normalization,
    normalize,
    save_json,
    select_device,
)
from train import batch_indices, score

plt.switch_backend("Agg")

FIGURES = ROOT / "reports" / "figures"
COLORS = ("#1F5673", "#C95337")


def finish(fig, filename):
    filename.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(filename, dpi=165, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def read(path):
    return json.loads(path.read_text())


def load_selected(name, device):
    run = read(RUNS / name / "metrics.json")
    kind = run["run"]["kind"]
    model = make_model(kind, pretrained=False)
    model.load_state_dict(
        torch.load(RUNS / name / "best.pth", map_location="cpu", weights_only=True)
    )
    return model.to(device).eval(), kind


@torch.inference_mode()
def predict_pixels(model, pixels, device, norm, batch_size):
    predictions = []
    for indices in batch_indices(len(pixels), batch_size):
        x = normalize(pixels[indices].to(device).float() / 255, norm)
        predictions.append(model(x).argmax(1).cpu().numpy())
    return np.concatenate(predictions)


def corruption(pixels, family, strength):
    levels = {
        "blur": (0.8, 1.6, 3.2),
        "noise": (6, 14, 28),
        "brightness": (0.8, 0.6, 0.4),
        "jpeg": (60, 30, 12),
    }
    value = levels[family][strength]
    raw = pixels.permute(0, 2, 3, 1).numpy()
    if family == "noise":
        rng = np.random.default_rng(2027)
        corrupted = np.empty_like(raw)
        for indices in batch_indices(len(raw), 128):
            noise = rng.normal(0, value, raw[indices].shape).astype(np.float32)
            corrupted[indices] = np.rint(np.clip(raw[indices] + noise, 0, 255)).astype(
                np.uint8
            )
    else:

        def transform(im):
            if family == "blur":
                return im.filter(ImageFilter.GaussianBlur(radius=value))
            if family == "brightness":
                return ImageEnhance.Brightness(im).enhance(value)
            with BytesIO() as buffer:
                im.save(buffer, format="JPEG", quality=value)
                buffer.seek(0)
                with Image.open(buffer) as decoded:
                    return decoded.convert("RGB")

        corrupted = np.stack(
            [np.asarray(transform(Image.fromarray(arr))) for arr in raw]
        )
    return torch.from_numpy(corrupted).permute(0, 3, 1, 2).contiguous(), value


def plot_robustness(rows, clean):
    titles = {
        "blur": "Размытие (радиус, px)",
        "noise": "Шум (σ, 0–255)",
        "brightness": "Яркость (множитель)",
        "jpeg": "JPEG (качество)",
    }
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    for ax, family in zip(axes.flat, titles):
        group = [row for row in rows if row["corruption"] == family]
        for role, name, color in zip(
            ("scratch", "final"), ("Своя CNN", "Финальная модель"), COLORS
        ):
            ax.plot(
                range(4),
                [clean[role]["macro_f1"]] + [row[role]["macro_f1"] for row in group],
                marker="o",
                color=color,
                label=name,
            )
        ax.set_xticks(range(4), ["Чистые"] + [str(row["parameter"]) for row in group])
        ax.set_title(titles[family])
        ax.set_ylabel("Macro-F1")
        ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=0.25)
    axes[0, 0].legend()
    finish(fig, FIGURES / "robustness.png")


def cam_for(model, kind, pixels, label, device):
    layer = model.blocks[-1][2] if kind == "cnn" else model.layer4
    activations = []
    hook = layer.register_forward_hook(lambda _, __, output: activations.append(output))
    try:
        x = normalize(pixels[None].to(device).float() / 255, normalization(device))
        x.requires_grad_()
        logits = model(x)
        (gradient,) = torch.autograd.grad(logits[0, label], activations[0])
        weights = gradient.mean(dim=(2, 3), keepdim=True)
        cam = (weights * activations[0]).sum(1, keepdim=True).relu()
        cam = F.interpolate(
            cam, size=(SIZE, SIZE), mode="bilinear", align_corners=False
        )[0, 0]
        cam = cam / cam.max().clamp_min(1e-8)
        return cam.detach().cpu().numpy()
    finally:
        hook.remove()


def plot_cam(model, kind, test, predictions, classes, device):
    rng = np.random.default_rng(2027)
    groups = (
        np.flatnonzero(predictions == test.labels),
        np.flatnonzero(predictions != test.labels),
    )
    fig, axs = plt.subplots(4, 4, figsize=(12, 12), layout="constrained")
    records = []
    for group_number, group in enumerate(groups):
        if len(group) < 8:
            raise ValueError(f"Недостаточно примеров для Grad-CAM: {len(group)}")
        for ax, i in zip(
            axs.ravel()[group_number * 8 : (group_number + 1) * 8],
            rng.choice(group, size=8, replace=False),
        ):
            y = int(test.labels[i])
            p = int(predictions[i])
            cam = cam_for(model, kind, test.pixels[i], p, device)
            mask = foreground_mask(test.names[i])
            mass = float(cam[mask].sum() / cam.sum()) if cam.sum() > 0 else None
            ax.imshow(test.pixels[i].permute(1, 2, 0).numpy())
            ax.imshow(cam, cmap="inferno", vmin=0, vmax=1, alpha=0.56 * cam)
            ax.set_title(
                f"Прогноз: {classes[p]}\nМетка: {classes[y]}",
                fontsize=9,
                color="#19613E" if p == y else "#9F2D28",
            )
            ax.axis("off")
            records.append(
                {
                    "image": test.names[i],
                    "target": y,
                    "prediction": p,
                    "foreground_cam_mass": mass,
                    "foreground_fraction": float(mask.mean()),
                }
            )
    fig.suptitle("Grad-CAM по предсказанному классу · сверху 8 верных, снизу 8 ошибок")
    finish(fig, ROOT / "demo" / "gradcam.png")
    return records


def confusion_fig(matrix, classes):
    proportions = matrix / matrix.sum(1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(11, 10), layout="constrained")
    im = ax.imshow(proportions, vmin=0, vmax=1, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes, rotation=75, ha="right", fontsize=7)
    ax.set_yticks(range(len(classes)), classes, fontsize=7)
    ax.set(
        xlabel="Предсказанная порода",
        ylabel="Истинная порода",
        title="Официальный test · нормировка по истинному классу",
    )
    fig.colorbar(im, ax=ax, shrink=0.7)
    finish(fig, FIGURES / "confusion_matrix.png")


def common_errors(matrix, test, predicted, classes):
    errors = matrix.copy()
    np.fill_diagonal(errors, 0)
    ranked = np.argsort(-errors, axis=None, kind="stable")
    pairs = zip(*np.unravel_index(ranked, errors.shape))
    rows = []
    fig, axes = plt.subplots(2, 3, figsize=(10, 6), layout="constrained")
    for ax, (y, p) in zip(axes.flat, pairs):
        count = int(errors[y, p])
        if count == 0:
            ax.axis("off")
            continue
        i = np.flatnonzero((test.labels == y) & (predicted == p))[0]
        ax.imshow(test.pixels[i].permute(1, 2, 0).numpy())
        ax.set_title(
            f"{classes[y]} → {classes[p]}\nОшибок этой пары: {count}", fontsize=9
        )
        ax.axis("off")
        rows.append(
            {
                "target": classes[y],
                "prediction": classes[p],
                "count": count,
                "image": test.names[i],
            }
        )
    finish(fig, FIGURES / "frequent_errors.png")
    return rows


@torch.inference_mode()
def latency(model, device):
    model.to(device).eval()
    x = torch.zeros(1, 3, SIZE, SIZE, device=device)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        if device.type == "mps":
            torch.mps.synchronize()

    for _ in range(20):
        model(x)
    sync()
    durations = []
    for _ in range(100):
        start = time.perf_counter()
        model(x)
        sync()
        durations.append((time.perf_counter() - start) * 1000)
    return {
        "median_ms": float(np.median(durations)),
        "p90_ms": float(np.quantile(durations, 0.9)),
        "input_size": SIZE,
        "batch": 1,
        "warmup": 20,
        "repetitions": 100,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", default=128, type=int)
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = select_device(args.device)
    selection = read(ROOT / "reports" / "selection.json")
    split = read(ROOT / "reports" / "split.json")
    classes = split["class_names"]
    test = load_pool("test")
    known = {row["image"] for part in ("train", "validation") for row in split[part]}
    if known.intersection(test.names):
        raise ValueError("ID официального test пересекаются с train/validation")
    for name, label in zip(test.names, test.labels):
        assert name.rsplit("_", 1)[0].replace("_", " ") == classes[label]

    norm = normalization(device)
    model_by_role, kinds = {}, {}
    clean, predictions = {}, {}
    for role in ("scratch", "final"):
        raw = selection[role]
        model, kind = load_selected(raw, device)
        kinds[role], model_by_role[role] = kind, model
        prediction = predict_pixels(model, test.pixels, device, norm, args.batch_size)
        predictions[role] = prediction
        clean[role] = score(test.labels, prediction)
        print(role, raw, clean[role], flush=True)

    matrix = confusion_matrix(
        test.labels, predictions["final"], labels=np.arange(CLASS_COUNT)
    )
    confusion_fig(matrix, classes)
    errors = common_errors(matrix, test, predictions["final"], classes)
    gradcam = plot_cam(
        model_by_role["final"],
        kinds["final"],
        test,
        predictions["final"],
        classes,
        device,
    )
    mask = torch.from_numpy(np.stack([foreground_mask(name) for name in test.names]))[
        :, None
    ]
    background, auxiliary_predictions = {}, {}
    for key, keep in (("foreground_only", mask), ("background_only", ~mask)):
        changed = torch.where(keep, test.pixels, 128)
        prediction = predict_pixels(
            model_by_role["final"], changed, device, norm, args.batch_size
        )
        background[key] = score(test.labels, prediction)
        auxiliary_predictions[key] = prediction.astype(np.uint8)

    rows = []
    for family in ("blur", "noise", "brightness", "jpeg"):
        for strength in range(3):
            pixels, value = corruption(test.pixels, family, strength)
            row = {"corruption": family, "strength": strength + 1, "parameter": value}
            for role, model in model_by_role.items():
                changed_predictions = predict_pixels(
                    model, pixels, device, norm, args.batch_size
                )
                row[role] = score(test.labels, changed_predictions)
                key = f"{family}_{strength + 1}_{role}"
                auxiliary_predictions[key] = changed_predictions.astype(np.uint8)
            rows.append(row)
            print(row, flush=True)
    plot_robustness(rows, clean)
    timings = {}
    for role, model in model_by_role.items():
        timings[role] = {"parameters": sum(p.numel() for p in model.parameters())}
        if device.type != "cpu":
            timings[role][device.type] = latency(model, device)
        timings[role]["cpu"] = latency(model, torch.device("cpu"))

    weights_dir = ROOT / "weights"
    weights_dir.mkdir(exist_ok=True)
    for role in ("scratch", "final"):
        shutil.copyfile(
            RUNS / selection[role] / "best.pth", weights_dir / f"{role}.pth"
        )
    save_json(
        weights_dir / "config.json",
        {"size": SIZE, "class_names": classes, "kinds": kinds},
    )
    np.savez_compressed(
        ROOT / "reports" / "test_aux_predictions.npz", **auxiliary_predictions
    )
    save_json(
        ROOT / "reports" / "test_predictions.json",
        [
            {"image": name, "target": int(label), "scratch": int(s), "final": int(f)}
            for name, label, s, f in zip(
                test.names, test.labels, predictions["scratch"], predictions["final"]
            )
        ],
    )
    per_class = f1_score(
        test.labels,
        predictions["final"],
        labels=np.arange(CLASS_COUNT),
        average=None,
        zero_division=0,
    )
    save_json(
        ROOT / "reports" / "test.json",
        {
            "test_size": len(test.names),
            "test_class_counts": np.bincount(test.labels).tolist(),
            "clean": clean,
            "per_class_f1": dict(zip(classes, per_class.tolist())),
            "background": background,
            "errors": errors,
            "gradcam": gradcam,
            "timings": timings,
            "robustness": rows,
        },
    )


if __name__ == "__main__":
    main()
