"""Лестница моделей и исследования. Здесь используются только train и validation."""

from __future__ import annotations

import argparse
import time
from dataclasses import asdict, dataclass
from statistics import mean, stdev

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.nn import functional as F

from pets import (
    CLASS_COUNT,
    ROOT,
    RUNS,
    SEEDS,
    SPLIT_SEED,
    augment,
    class_names,
    foreground_mask,
    load_pool,
    make_model,
    normalization,
    normalize,
    parameters_for_training,
    partition,
    save_json,
    seed_all,
    select_device,
    subset_indices,
    training_mode,
)


@dataclass(frozen=True)
class Run:
    kind: str
    aug: str
    seed: int
    epochs: int
    fraction: float = 1.0

    @property
    def name(self):
        return f"{self.kind}-{self.aug}-{round(self.fraction * 100):03d}-s{self.seed}-e{self.epochs}"


def batch_indices(n, batch_size, rng=None):
    indices = np.arange(n) if rng is None else rng.permutation(n)
    for start in range(0, n, batch_size):
        yield indices[start : start + batch_size]


def tensor_data(pool, device):
    return pool.pixels.to(device), torch.from_numpy(pool.labels).to(device)


def score(targets, predicted):
    y = np.asarray(targets)
    prediction = np.asarray(predicted)
    return {
        "accuracy": float((prediction == y).mean()),
        "macro_f1": float(
            f1_score(
                y,
                prediction,
                labels=np.arange(CLASS_COUNT),
                average="macro",
                zero_division=0,
            )
        ),
    }


@torch.inference_mode()
def predict(model, tensors, batch_size, norm):
    model.eval()
    pixels, labels = tensors
    predictions, losses = [], []
    for indices in batch_indices(len(labels), batch_size):
        x = normalize(pixels[indices].float() / 255, norm)
        logits = model(x)
        predictions.append(logits.argmax(dim=1))
        losses.append(F.cross_entropy(logits, labels[indices], reduction="sum"))
    return torch.cat(predictions).cpu().numpy(), torch.stack(losses).sum().item() / len(
        labels
    )


def fit(run, train, val, device, batch_size, amp):
    output = RUNS / run.name
    state = output / "best.pth"
    result = output / "metrics.json"
    if result.exists() and state.exists():
        import json

        previous = json.loads(result.read_text())
        recorded_settings = (
            previous["batch_size"],
            previous["device"],
            previous["amp"],
        )
        if recorded_settings != (batch_size, str(device), amp):
            raise ValueError(
                f"{run.name}: параметры запуска отличаются от сохранённого прогона"
            )
        return previous

    seed_all(run.seed)
    rng = np.random.default_rng(run.seed)
    train = train.take(subset_indices(train.labels, run.fraction, run.seed))
    train_pixels, train_labels = tensor_data(train, device)
    val_data = tensor_data(val, device)
    norm = normalization(device)
    masks = None
    if run.aug == "broken":
        masks = torch.from_numpy(
            np.stack([foreground_mask(name) for name in train.names])
        )
        masks = masks.to(device)[:, None, :, :]

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    model = make_model(run.kind, pretrained=run.kind != "cnn").to(device)
    optimizer = torch.optim.AdamW(
        parameters_for_training(model, run.kind), weight_decay=0.01
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=run.epochs)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    history = []
    best = None
    output.mkdir(parents=True, exist_ok=True)
    total_start = time.perf_counter()
    for epoch in range(1, run.epochs + 1):
        training_mode(model, run.kind)
        batch_losses, batch_correct, batch_sizes = [], [], []
        for indices in batch_indices(len(train.labels), batch_size, rng):
            y = train_labels[indices]
            foreground = masks[indices] if masks is not None else None
            x = augment(
                train_pixels[indices].float() / 255,
                run.aug,
                rng=rng,
                foreground=foreground,
            )
            if run.aug == "mixup":
                lam = float(rng.beta(0.25, 0.25))
                partner = rng.permutation(len(indices))
                x = lam * x + (1 - lam) * x[partner]
            else:
                lam = 1.0

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                logits = model(normalize(x, norm))
                loss = F.cross_entropy(logits, y)
                if run.aug == "mixup":
                    loss = lam * loss + (1 - lam) * F.cross_entropy(logits, y[partner])
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            batch_losses.append(loss.detach() * len(indices))
            prediction = logits.detach().argmax(dim=1)
            correct = lam * (prediction == y).sum()
            if run.aug == "mixup":
                correct += (1 - lam) * (prediction == y[partner]).sum()
            batch_correct.append(correct)
            batch_sizes.append(len(indices))

        scheduler.step()
        validation_prediction, val_loss = predict(model, val_data, batch_size, norm)
        metrics = score(val.labels, validation_prediction)
        row = {
            "epoch": epoch,
            "train_loss": torch.stack(batch_losses).sum().item() / sum(batch_sizes),
            "train_accuracy": torch.stack(batch_correct).sum().item()
            / sum(batch_sizes),
            "val_loss": val_loss,
            "val_accuracy": metrics["accuracy"],
            "val_macro_f1": metrics["macro_f1"],
        }
        if not all(np.isfinite(value) for value in row.values()):
            raise RuntimeError(
                f"{run.name}: бесконечная метрика или NaN на эпохе {epoch}"
            )
        history.append(row)
        if best is None or row["val_macro_f1"] > best["val_macro_f1"]:
            best = row
            temporary = state.with_suffix(".tmp")
            torch.save(
                {k: v.detach().cpu() for k, v in model.state_dict().items()}, temporary
            )
            temporary.replace(state)
            np.save(
                output / "val_prediction.npy", validation_prediction, allow_pickle=False
            )
        print(
            f"{run.name}  {epoch:2d}/{run.epochs}  F1={row['val_macro_f1']:.4f}"
            f"  loss={row['train_loss']:.3f}  {time.perf_counter() - total_start:.1f}s",
            flush=True,
        )

    record = {
        "run": asdict(run),
        "name": run.name,
        "train_size": len(train.names),
        "val_size": len(val.names),
        "batch_size": batch_size,
        "device": str(device),
        "amp": amp,
        "elapsed": time.perf_counter() - total_start,
        "history": history,
        "best": best,
    }
    save_json(result, record)
    return record


def ladder(config, go):
    records = {}
    decisions = []
    incumbent = None
    for kind, aug in (
        ("cnn", "none"),
        ("cnn", "geo"),
        ("probe", "geo"),
        ("finetune", "geo"),
    ):
        epochs = config.cnn_epochs if kind == "cnn" else config.transfer_epochs
        attempts = [go(Run(kind, aug, seed, epochs)) for seed in SEEDS]
        scores = [item["best"]["val_macro_f1"] for item in attempts]
        accuracy = [item["best"]["val_accuracy"] for item in attempts]
        if incumbent is None:
            accepted = True
            gain, noise = None, None
        else:
            gain = mean(scores) - incumbent["f1_mean"]
            noise = max(stdev(scores), incumbent["f1_sd"])
            accepted = gain > noise

        step = {
            "kind": kind,
            "aug": aug,
            "f1_mean": mean(scores),
            "f1_sd": stdev(scores),
            "accuracy_mean": mean(accuracy),
            "accuracy_sd": stdev(accuracy),
            "scores": scores,
            "gain": gain,
            "noise": noise,
            "accepted": accepted,
            "runs": [item["name"] for item in attempts],
        }
        decisions.append(step)
        records[kind, aug] = step
        if accepted:
            incumbent = step
        save_json(ROOT / "reports" / "ladder.json", decisions)

    scratch = (
        records["cnn", "geo"]
        if records["cnn", "geo"]["accepted"]
        else records["cnn", "none"]
    )
    # Обе transfer-ступени используют одинаковую геометрию. Сравнение парное по seed.
    probe, tuned = records["probe", "geo"], records["finetune", "geo"]
    transfer = (
        tuned
        if tuned["f1_mean"] - probe["f1_mean"] > max(probe["f1_sd"], tuned["f1_sd"])
        else probe
    )
    return scratch, transfer, incumbent


def studies(config, go, scratch, transfer):
    volume, augmentation = [], []
    for choice in (scratch, transfer):
        kind = choice["kind"]
        epochs = config.cnn_epochs if kind == "cnn" else config.transfer_epochs
        for fraction in (0.10, 0.25, 0.50, 1.00):
            for seed in SEEDS:
                item = go(Run(kind, choice["aug"], seed, epochs, fraction))
                volume.append(item["name"])
            save_json(ROOT / "reports" / "volume_runs.json", volume)

    for kind in ("cnn", "finetune"):
        epochs = config.cnn_epochs if kind == "cnn" else config.transfer_epochs
        for level in ("none", "geo", "color", "mixup", "broken"):
            for seed in SEEDS:
                item = go(Run(kind, level, seed, epochs))
                augmentation.append(item["name"])
            save_json(ROOT / "reports" / "augmentation_runs.json", augmentation)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", default=128, type=int)
    parser.add_argument("--cnn-epochs", default=40, type=int)
    parser.add_argument("--transfer-epochs", default=22, type=int)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--stage", choices=("smoke", "ladder", "full"), default="full")
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = select_device(args.device)
    amp = (device.type == "cuda") if args.amp is None else args.amp
    train, val = partition(load_pool("trainval"))
    print(f"{device=} {amp=} train={len(train.names)} val={len(val.names)}", flush=True)

    if args.stage == "smoke":
        fit(
            Run("cnn", "geo", SEEDS[0], 1, 0.10),
            train,
            val,
            device,
            args.batch_size,
            amp,
        )
        fit(
            Run("finetune", "geo", SEEDS[0], 1, 0.10),
            train,
            val,
            device,
            args.batch_size,
            amp,
        )
        return

    save_json(
        ROOT / "reports" / "split.json",
        {
            "split_seed": SPLIT_SEED,
            "class_names": class_names(train),
            "train": [
                {"image": name, "label": int(label)}
                for name, label in zip(train.names, train.labels)
            ],
            "validation": [
                {"image": name, "label": int(label)}
                for name, label in zip(val.names, val.labels)
            ],
        },
    )

    def go(run):
        return fit(run, train, val, device, args.batch_size, amp)

    scratch, transfer, overall = ladder(args, go)
    # Seed фиксирован заранее, чтобы не выбрать самый удачный отдельный запуск.
    selection = {
        "scratch": scratch["runs"][0],
        "transfer": transfer["runs"][0],
        "final": overall["runs"][0],
        "seed": SEEDS[0],
    }
    save_json(ROOT / "reports" / "selection.json", selection)
    if args.stage == "full":
        studies(args, go, scratch, transfer)


if __name__ == "__main__":
    main()
