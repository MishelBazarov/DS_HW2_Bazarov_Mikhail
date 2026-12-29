"""Сборка графиков и README из сохранённых метрик."""

from __future__ import annotations

import json
import platform
import subprocess
from statistics import mean, stdev

import matplotlib.pyplot as plt
import numpy as np

from pets import ROOT, RUNS, save_json

plt.switch_backend("Agg")

REPORT = ROOT / "reports"
FIG = REPORT / "figures"
MODEL_NAMES = {
    "cnn": "Своя CNN",
    "probe": "ResNet-18, линейная проба",
    "finetune": "ResNet-18, дообучение layer4",
}
AUG_NAMES = {
    "none": "Без аугментаций",
    "geo": "Геометрия",
    "color": "+ цвет",
    "mixup": "+ MixUp",
    "broken": "Животное закрыто",
}
PALETTE = ("#1F5673", "#C95337")


def read(path):
    return json.loads(path.read_text())


def record(name):
    return read(RUNS / name / "metrics.json")


def finish(fig, filename):
    fig.savefig(FIG / filename, dpi=165, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def aggregate(rows):
    groups = {}
    for row in rows:
        run = row["run"]
        key = (run["kind"], run["aug"], run["fraction"])
        groups.setdefault(key, []).append(row)
    result = []
    for (kind, aug, fraction), attempts in groups.items():
        numbers = {
            metric: [r["best"][f"val_{metric}"] for r in attempts]
            for metric in ("accuracy", "macro_f1")
        }
        result.append(
            dict(
                kind=kind,
                aug=aug,
                fraction=fraction,
                train_size=attempts[0]["train_size"],
                **{metric: mean(values) for metric, values in numbers.items()},
                **{f"{metric}_sd": stdev(values) for metric, values in numbers.items()},
            )
        )
    return result


def pm(row, metric):
    return f"{row[metric]:.4f} ± {row[f'{metric}_sd']:.4f}"


def curves(selection, records):
    fig, grid = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    for color, axrow, role in zip(PALETTE, grid, ("scratch", "final")):
        row = records[selection[role]]
        name = MODEL_NAMES[row["run"]["kind"]]
        for ax, metric, y_label in zip(
            axrow, ("loss", "accuracy"), ("Cross-entropy", "Accuracy")
        ):
            for part, style in (("train", "-"), ("val", "--")):
                history = row["history"]
                ax.plot(
                    [point["epoch"] for point in history],
                    [point[f"{part}_{metric}"] for point in history],
                    style,
                    color=color,
                    marker="o",
                    label=part,
                )
            ax.axvline(row["best"]["epoch"], lw=1, color="#666666", alpha=0.5)
            ax.set(title=name, xlabel="Эпоха", ylabel=y_label)
            last = len(row["history"])
            stride = 5 if last >= 30 else 4
            ticks = [1, *range(stride, last + 1, stride)]
            if last - ticks[-1] >= 2:
                ticks.append(last)
            ax.set_xticks(ticks)
            ax.grid(axis="y", alpha=0.25)
            ax.legend()
    finish(fig, "learning_curves.png")


def volume_plot(rows):
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for color, kind in zip(PALETTE, dict.fromkeys(row["kind"] for row in rows)):
        entries = [row for row in rows if row["kind"] == kind]
        ax.errorbar(
            [row["fraction"] * 100 for row in entries],
            [row["macro_f1"] for row in entries],
            yerr=[row["macro_f1_sd"] for row in entries],
            marker="o",
            capsize=3,
            color=color,
            label=MODEL_NAMES[kind],
        )
    ax.set_xticks([10, 25, 50, 100])
    ax.set(
        xlabel="Доля полного train (%)", ylabel="Macro-F1 на validation", ylim=(0, 1)
    )
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    finish(fig, "volume.png")


def augmentation_plot(rows):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    for ax, color, kind in zip(axes, PALETTE, ("cnn", "finetune")):
        entries = [row for row in rows if row["kind"] == kind]
        y = [row["macro_f1"] for row in entries]
        bars = ax.bar(
            range(len(y)),
            y,
            yerr=[row["macro_f1_sd"] for row in entries],
            capsize=3,
            color=[color, color, color, color, "#776982"],
        )
        ax.bar_label(
            bars, labels=[f"{value:.3f}" for value in y], padding=4, fontsize=8
        )
        ax.set_xticks(range(len(y)), AUG_NAMES.values(), rotation=25, ha="right")
        ax.set(title=MODEL_NAMES[kind], ylim=(0, 1.05), ylabel="Macro-F1 на validation")
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
    finish(fig, "augmentations.png")


def table(head, rows):
    return "\n".join(
        [
            "| " + " | ".join(head) + " |",
            "| " + " | ".join("---" for _ in head) + " |",
            *("| " + " | ".join(map(str, row)) + " |" for row in rows),
        ]
    )


def val_table(rows):
    return table(
        ("Модель", "Аугментации", "Снимки train", "Accuracy ± SD", "Macro-F1 ± SD"),
        [
            (
                MODEL_NAMES[r["kind"]],
                AUG_NAMES[r["aug"]],
                r["train_size"],
                pm(r, "accuracy"),
                pm(r, "macro_f1"),
            )
            for r in rows
        ],
    )


def gap_line(rows):
    cnn = [row for row in rows if row["kind"] == "cnn"]
    transfer = [row for row in rows if row["kind"] != "cnn"]
    comparisons = [
        (a["fraction"], b["macro_f1"] - a["macro_f1"]) for a, b in zip(cnn, transfer)
    ]
    description = ", ".join(
        f"{fraction:.0%}: {gap:+.4f}" for fraction, gap in comparisons
    )
    full_gap = comparisons[-1][1]
    result = (
        "На полном train своя CNN осталась ниже ResNet-18."
        if full_gap > 0
        else "На полном train своя CNN сравнялась с ResNet-18 или обошла её."
    )
    return (
        f"{result} Разница ResNet-18 минус CNN на 10/25/50/100% train — {description}."
    )


def augment_line(rows):
    summaries = []
    for kind in ("cnn", "finetune"):
        values = {row["aug"]: row["macro_f1"] for row in rows if row["kind"] == kind}
        best = max((key for key in values if key != "broken"), key=values.get)
        erased = values["broken"] - values["geo"]
        summaries.append(
            f"{MODEL_NAMES[kind]} — лучший допустимый уровень «{AUG_NAMES[best]}» "
            f"({values[best]:.4f}), закрытие животного изменило F1 на {erased:+.4f} "
            "относительно геометрии."
        )
    return " ".join(summaries)


def robust_line(test):
    worst = max(
        test["robustness"],
        key=lambda row: test["clean"]["final"]["macro_f1"] - row["final"]["macro_f1"],
    )
    names = {
        "blur": "размытие",
        "noise": "шум",
        "brightness": "снижение яркости",
        "jpeg": "сжатие JPEG",
    }
    drop = test["clean"]["final"]["macro_f1"] - worst["final"]["macro_f1"]
    return (
        f"Наибольшее падение у финальной модели дало {names[worst['corruption']]} "
        f"на уровне {worst['strength']}: −{drop:.4f} macro-F1."
    )


def compact_counts(labels, n_classes):
    counts = np.bincount(labels, minlength=n_classes)
    return f"{counts.min()}–{counts.max()}"


def build_readme(split, arch, test, ladder, volume, augmentation, selection, records):
    final = records[selection["final"]]
    cnn = records[selection["scratch"]]
    classes = split["class_names"]
    score = test["clean"]["final"]
    hardware = platform.processor() or platform.machine()
    if platform.system() == "Darwin":
        description = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            check=False,
        )
        hardware = description.stdout.strip() or hardware
    split_rows = [
        (
            "Train",
            len(split["train"]),
            compact_counts([v["label"] for v in split["train"]], len(classes)),
        ),
        (
            "Validation",
            len(split["validation"]),
            compact_counts([v["label"] for v in split["validation"]], len(classes)),
        ),
        (
            "Официальный test",
            test["test_size"],
            f"{min(test['test_class_counts'])}–{max(test['test_class_counts'])}",
        ),
    ]
    ladder_rows = [
        (
            f"{MODEL_NAMES[s['kind']]} · {AUG_NAMES[s['aug']].lower()}",
            " / ".join(f"{x:.4f}" for x in s["scores"]),
            f"{s['accuracy_mean']:.4f} ± {s['accuracy_sd']:.4f}",
            f"{s['f1_mean']:.4f} ± {s['f1_sd']:.4f}",
            "—" if s["gain"] is None else f"{s['gain']:+.4f} / {s['noise']:.4f}",
            "Да" if s["accepted"] else "Нет",
        )
        for s in ladder
    ]
    arch_rows = [
        (
            row["block"],
            " × ".join(map(str, row["output"])),
            row["parameters"],
            f"{row['receptive_field']} × {row['receptive_field']}",
            row["jump"] or "—",
        )
        for row in arch["blocks"]
    ]
    timings = test["timings"]
    gpu = next((key for key in ("mps", "cuda") if key in timings["final"]), None)
    evaluation_rows = []
    for role, name in (("scratch", "Своя CNN"), ("final", "Финальная")):
        item = timings[role]
        f = test["clean"][role]
        cpu = item["cpu"]
        gpu_text = (
            f"{item[gpu]['median_ms']:.2f} / {item[gpu]['p90_ms']:.2f}" if gpu else "—"
        )
        evaluation_rows.append(
            (
                name,
                f"{f['accuracy']:.4f}",
                f"{f['macro_f1']:.4f}",
                item["parameters"],
                f"{cpu['median_ms']:.2f} / {cpu['p90_ms']:.2f}",
                gpu_text,
            )
        )

    errors = table(
        ("Метка", "Прогноз", "Число", "Пример"),
        [
            (e["target"], e["prediction"], e["count"], e["image"])
            for e in test["errors"]
        ],
    )
    class_counts = {
        part: np.bincount([r["label"] for r in split[part]], minlength=len(classes))
        for part in ("train", "validation")
    }
    class_rows = [
        (
            name,
            class_counts["train"][idx],
            class_counts["validation"][idx],
            test["test_class_counts"][idx],
            f"{test['per_class_f1'][name]:.4f}",
        )
        for idx, name in enumerate(classes)
    ]
    low_transfer = next(
        r for r in volume if r["kind"] != "cnn" and r["fraction"] == 0.1
    )
    full_cnn = next(r for r in volume if r["kind"] == "cnn" and r["fraction"] == 1.0)
    low_data_delta = low_transfer["macro_f1"] - full_cnn["macro_f1"]
    parameter_ratio = timings["final"]["parameters"] / timings["scratch"]["parameters"]
    cpu_ratio = (
        timings["final"]["cpu"]["median_ms"] / timings["scratch"]["cpu"]["median_ms"]
    )
    worst_class = min(test["per_class_f1"], key=test["per_class_f1"].get)
    worst_class_score = test["per_class_f1"][worst_class]
    foreground, background = (
        test["background"]["foreground_only"],
        test["background"]["background_only"],
    )

    document = f"""# ДЗ 2 · Распознавание пород на Oxford-IIIT Pet

Михаил Базаров · Deep Learning 2027 · вариант B

**Официальный test ({test["test_size"]} снимков)** — accuracy **{
        score["accuracy"]:.4f}**, macro-F1 **{
        score["macro_f1"]:.4f}**. Финальная модель — {
        MODEL_NAMES[final["run"]["kind"]]
    }.

## Данные и разбиение

Oxford-IIIT Pet содержит 37 пород кошек и собак. Взял все породы из официального разбиения. Породы отличаются в том числе небольшими деталями головы и шерсти, поэтому здесь интересно сравнить свою CNN с моделью, которая уже училась на ImageNet. Trimap позволяет проверить влияние фона. [Oxford-IIIT Pet, Visual Geometry Group](https://robots.ox.ac.uk/~vgg/data/pets/)

{table(("Часть", "Снимки", "На породу, min–max"), split_rows)}

Из trainval отложил 20% в validation со стратификацией и seed {
        split["split_seed"]
    }. Test открыт после фиксации конфигураций и чекпоинтов. Подмножества для исследования объёма вложены друг в друга и сохраняют доли классов. Все модели получают RGB 96 × 96 с билинейным ресайзом и фиксированной нормализацией ImageNet. Растягивание до квадрата меняет пропорции объекта. Списки файлов сохранены в [разбиении](reports/split.json).

## Своя CNN

![Архитектура CNN и размеры тензоров](reports/figures/cnn_architecture.png)

[Редактируемая схема](reports/figures/cnn_architecture.drawio)

{
        table(
            (
                "Слой",
                "Выход C × H × W",
                "Параметры",
                "Рецептивное поле",
                "Шаг во входе",
            ),
            arch_rows,
        )
    }

Для каждого Conv или pooling использовал `r_new = r + (kernel − 1) × jump` и `jump_new = jump × stride`. Проверил поле центральной ячейки четвёртого блока обратным проходом. Положительные фильтры держат ReLU открытыми и позволяют измерить геометрическую область влияния. Ненулевой градиент занял 46 × 46 пикселей. После глобального пулинга модель агрегирует карту целиком.

![Градиентная проверка рецептивного поля](reports/figures/receptive_field.png)

## Обучение и выбор модели

AdamW с weight decay 0,01, cosine schedule, batch size {
        final["batch_size"]
    }. Своя CNN обучалась {
        cnn["run"]["epochs"]
    } эпох с LR 0,003, transfer-конфигурации — {
        final["run"]["epochs"]
    } эпох. В линейной пробе обучал только голову. При fine-tuning разморозил layer4 с LR 0,0007, у головы оставил 0,003. Статистики BatchNorm предобученной сети фиксированы. Веса ResNet-18 — torchvision ImageNet-1K через timm.

После короткого прогона на 8 эпох увеличил общий бюджет своей CNN, поскольку её validation macro-F1 продолжал расти. Использовал три сида 42, 137, 281. После каждой эпохи измерял validation и сохранял чекпоинт с максимальным macro-F1. Изменение принимал при выигрыше над принятой конфигурацией больше максимального выборочного SD двух сравниваемых групп. На ступени перехода к линейной пробе геометрия совпадает со второй ступенью. Для финальной оценки заранее фиксирован seed 42. Прогоны — {
        hardware
    }, `{final["device"]}`, смешанная точность {
        "включена" if final["amp"] else "выключена"
    }.

{
        table(
            (
                "Ступень",
                "F1 по сидам",
                "Accuracy, среднее ± SD",
                "Macro-F1, среднее ± SD",
                "Прирост / порог",
                "Принята",
            ),
            ladder_rows,
        )
    }

![Кривые обучения](reports/figures/learning_curves.png)

## Сколько нужно данных

Подвыборки менял только в train. Validation и бюджет эпох фиксированы. Для каждой доли три сида: 42, 137 и 281. На графике среднее по сидам и выборочное стандартное отклонение.

{
        table(
            ("Модель", "Доля train", "Снимки", "Accuracy ± SD", "Macro-F1 ± SD"),
            [
                (
                    MODEL_NAMES[r["kind"]],
                    f"{r['fraction']:.0%}",
                    r["train_size"],
                    pm(r, "accuracy"),
                    pm(r, "macro_f1"),
                )
                for r in volume
            ],
        )
    }

{gap_line(volume)}

![Зависимость от объёма train](reports/figures/volume.png)

## Аугментации

Геометрия — случайное горизонтальное отражение, поворот до 12°, масштабирование с crop и сдвиг. Цвет добавляет изменения яркости, контраста и оттенка. MixUp с Beta(0,25; 0,25) смешивает пару изображений и соответствующие потери. Отдельно проверил вариант, в котором на train закрывается животное вместе с границей маски, а метка породы сохраняется. Его сравниваю с той же геометрией. Все результаты ниже на неизменном validation по трём сидам.

{val_table(augmentation)}

{augment_line(augmentation)}

![Сравнение аугментаций](reports/figures/augmentations.png)

## Финальная оценка и ошибки

{
        table(
            (
                "Модель",
                "Accuracy",
                "Macro-F1",
                "Параметры",
                "CPU p50 / p90, мс",
                "GPU p50 / p90, мс",
            ),
            evaluation_rows,
        )
    }

Время — один forward FP32, batch 1, вход 96 × 96, 20 прогревов, 100 замеров. CPU использует четыре потока. Для GPU ожидал завершения вычислений на каждом замере. Замер начинается после подготовки и переноса входа.

![Матрица ошибок с нормировкой по истинному классу](reports/figures/confusion_matrix.png)

{errors}

![Примеры наиболее частых направленных ошибок](reports/figures/frequent_errors.png)

На снимках проверял видимость морды, ушей и рисунка шерсти. Разбор визуальных признаков — гипотеза о причине ошибки.

<details>
<summary>F1 по всем 37 породам</summary>

{table(("Порода", "Train", "Validation", "Test", "F1 на test"), class_rows)}

</details>

## Grad-CAM и проверка фона

В галерее восемь верных и восемь ошибочных предсказаний. Карта рассчитана для предсказанной породы по последней свёрточной карте. Разрешение самой карты ниже 96 × 96, для наложения использована билинейная интерполяция.

[Галерея Grad-CAM](demo/gradcam.png) · [Проверка по каждому снимку](reports/test.json)

На чистом test macro-F1 равен {score["macro_f1"]:.4f}, только с животным — {
        foreground["macro_f1"]:.4f},
только с фоном — {
        background[
            "macro_f1"
        ]:.4f}. В обоих вмешательствах закрытая часть заменена одинаковым серым цветом.
Маска меняет вид изображения и оставляет силуэт животного. Разницу метрик трактую как результат этого вмешательства.

## Дополнительное исследование · устойчивость

К двум зафиксированным моделям применил размытие, гауссов шум, снижение яркости и JPEG-сжатие. Для каждого искажения три уровня, одна и та же версия снимка для обеих моделей. Метрики по четырём семействам и уровням также сохранены в [test.json](reports/test.json).

![Устойчивость двух моделей](reports/figures/robustness.png)

{robust_line(test)}

## Выводы

1. ResNet-18 на 10% train даёт разницу {
        low_data_delta:+.4f} macro-F1 относительно своей CNN на 100% train. Это сравнение описывает эффект предобучения вместе с различиями архитектуры и протокола обучения.
2. У финальной модели в {
        parameter_ratio:.1f} раза больше параметров. Отношение её медианного времени к CNN на CPU равно {
        cpu_ratio:.2f} при batch 1. Для выбора модели на устройстве полезнее смотреть на измеренное время, чем только на параметрический размер.
3. Самая слабая порода на официальном test — {worst_class} с F1 {
        worst_class_score:.4f}. Следующий эксперимент — проверить эти ошибки на validation с более крупным входом, где лучше видны детали морды и шерсти.

## Как повторить

Команды выполняются из корня репозитория в Python 3.12. Папка `runs/` кэширует завершённые прогоны, чтобы возобновлять лестницу после прерывания между запусками.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export SSL_CERT_FILE="$(python -m certifi)"
python data/download.py
python src/architecture.py
python src/train.py{" --amp" if final["amp"] else ""}
python src/evaluate.py
python src/report.py
python src/check.py
```

Устройство выбирается автоматически. Можно указать `--device cpu`, `--device mps` или `--device cuda`. На CPU используй `--no-amp`. Команда обучения использует train и validation. Команда оценки читает официальный test после фиксации модели. Для одного снимка с сохранёнными весами:

```bash
python src/infer.py path/to/pet.jpg --top 3
```

[Выполненный ноутбук](notebooks/HW2_Oxford_Pet.ipynb) · [Веса и классы](weights/) · [История запусков](reports/runs.json) · [Предсказания на test](reports/test_predictions.json) · [Аудит](reports/audit.json)

Изображения в демонстрации взяты из Oxford-IIIT Pet, O. M. Parkhi, A. Vedaldi, A. Zisserman и C. V. Jawahar.
Лицензия датасета и иллюстраций — [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
Снимки уменьшены до 96 × 96, на часть наложен Grad-CAM. Права на исходные фотографии остаются у их авторов.
"""
    (ROOT / "README.md").write_text(document)


def main():
    split, arch, test, ladder, selection = (
        read(REPORT / file)
        for file in (
            "split.json",
            "architecture.json",
            "test.json",
            "ladder.json",
            "selection.json",
        )
    )
    volume = [record(name) for name in read(REPORT / "volume_runs.json")]
    augmentation = [record(name) for name in read(REPORT / "augmentation_runs.json")]
    names = [name for step in ladder for name in step["runs"]]
    names += [row["name"] for row in volume + augmentation]
    records = {name: record(name) for name in dict.fromkeys(names)}
    save_json(REPORT / "runs.json", records)
    volume, augmentation = aggregate(volume), aggregate(augmentation)
    save_json(REPORT / "studies.json", {"volume": volume, "augmentation": augmentation})
    curves(selection, records)
    volume_plot(volume)
    augmentation_plot(augmentation)
    build_readme(split, arch, test, ladder, volume, augmentation, selection, records)


if __name__ == "__main__":
    main()
