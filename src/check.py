"""Аудит разбиения и пересчёт опубликованных метрик по меткам и прогнозам."""

import argparse
import itertools
import json
from hashlib import sha256

import numpy as np
from sklearn.metrics import f1_score

from pets import (
    CLASS_COUNT,
    ROOT,
    RUNS,
    SEEDS,
    load_pool,
    partition,
    save_json,
    subset_indices,
)
from train import score


def read(name):
    return json.loads((ROOT / "reports" / f"{name}.json").read_text())


def matches_by_pixels(first, second):
    signatures = {}
    for name, pixels in zip(first.names, first.pixels.numpy()):
        signatures.setdefault(sha256(pixels.tobytes()).digest(), []).append(name)
    matches = []
    for name, pixels in zip(second.names, second.pixels.numpy()):
        matches.extend(
            [other, name]
            for other in signatures.get(sha256(pixels.tobytes()).digest(), ())
        )
    return matches


def validate_split(train, val):
    assert set(train.names).isdisjoint(val.names)
    assert len(set(train.names + val.names)) == len(train.names) + len(val.names)
    assert np.unique(train.labels).size == np.unique(val.labels).size == CLASS_COUNT
    for seed in SEEDS:
        subsets = [
            set(subset_indices(train.labels, part, seed))
            for part in (0.1, 0.25, 0.5, 1)
        ]
        assert all(a < b for a, b in itertools.pairwise(subsets))
        assert all(
            np.unique(train.labels[list(subset)]).size == CLASS_COUNT
            for subset in subsets
        )
    return matches_by_pixels(train, val)


def check_validation(val, records):
    result_path = ROOT / "reports" / "validation_predictions.npz"
    predictions = {}
    for name, record in records.items():
        labels = np.load(RUNS / name / "val_prediction.npy", allow_pickle=False)
        assert labels.shape == (len(val.names),)
        assert 0 <= labels.min() <= labels.max() < CLASS_COUNT
        metrics = score(val.labels, labels)
        for key, number in metrics.items():
            assert abs(number - record["best"][f"val_{key}"]) < 1e-12
        history = record["history"]
        assert len(history) == record["run"]["epochs"]
        assert record["best"] == max(history, key=lambda row: row["val_macro_f1"])
        predictions[name] = labels.astype(np.uint8)
    np.savez_compressed(result_path, **predictions)


def check_test(test):
    predictions = read("test_predictions")
    metrics = read("test")
    assert [row["image"] for row in predictions] == test.names
    assert [row["target"] for row in predictions] == test.labels.tolist()
    for role in ("scratch", "final"):
        labels = np.array([row[role] for row in predictions])
        assert 0 <= labels.min() <= labels.max() < CLASS_COUNT
        assert score(test.labels, labels) == metrics["clean"][role]
    classes = read("split")["class_names"]
    final_labels = np.array([row["final"] for row in predictions])
    recalculated = f1_score(
        test.labels,
        final_labels,
        labels=np.arange(CLASS_COUNT),
        average=None,
        zero_division=0,
    )
    assert np.allclose(recalculated, [metrics["per_class_f1"][c] for c in classes])
    assert len(metrics["gradcam"]) == 16
    assert sum(row["target"] == row["prediction"] for row in metrics["gradcam"]) == 8
    assert len(metrics["robustness"]) == 12
    with np.load(
        ROOT / "reports" / "test_aux_predictions.npz", allow_pickle=False
    ) as auxiliary:
        for key, measure in metrics["background"].items():
            assert score(test.labels, auxiliary[key]) == measure
        for row in metrics["robustness"]:
            for role in ("scratch", "final"):
                key = f"{row['corruption']}_{row['strength']}_{role}"
                assert score(test.labels, auxiliary[key]) == row[role]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-only", action="store_true")
    args = parser.parse_args()
    base = load_pool("trainval")
    train, val = partition(base)
    overlaps = validate_split(train, val)
    print(
        f"Train: {len(train.names)}, validation: {len(val.names)}, совпадений пикселей: {len(overlaps)}"
    )
    if overlaps:
        print(overlaps)
    if args.train_only:
        return
    test = load_pool("test")
    assert set(base.names).isdisjoint(test.names)
    overlaps_test = matches_by_pixels(base, test)
    records = read("runs")
    check_validation(val, records)
    check_test(test)
    save_json(
        ROOT / "reports" / "audit.json",
        {
            "validation_runs": len(records),
            "train_val_identical_pixels": overlaps,
            "trainval_test_identical_pixels": overlaps_test,
            "test_predictions": len(test.names),
        },
    )
    print(
        f"Пересчитаны {len(records)} прогонов validation и обе итоговые метрики test."
    )
    print(f"Совпадающие пиксели trainval/test: {len(overlaps_test)}")


if __name__ == "__main__":
    main()
