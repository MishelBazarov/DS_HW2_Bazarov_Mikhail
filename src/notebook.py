"""Создаёт ноутбук-разбор, который читает результаты завершённых запусков."""

from pathlib import Path

import nbformat as nb

ROOT = Path(__file__).resolve().parents[1]
md = nb.v4.new_markdown_cell
code = nb.v4.new_code_cell


def main():
    cells = [
        md("""# ДЗ 2 · Oxford-IIIT Pet
Михаил Базаров. Вариант B, классификация 37 пород. Эксперименты запускаются через
`src/train.py`. Здесь проверка разбиения и разбор полученных чисел. Все ячейки
можно повторно выполнить после команд из README."""),
        code("""import json
from pathlib import Path

from IPython.display import Image, display
import pandas as pd

root = Path.cwd()
if not (root / "reports" / "split.json").exists():
    root = root.parent
reports = root / "reports"

def read(name):
    return json.loads((reports / f"{name}.json").read_text())

def figure(name):
    display(Image(filename=str(reports / "figures" / f"{name}.png")))

split, architecture, test, runs = (read(name) for name in ("split", "architecture", "test", "runs"))
selection = read("selection")
print(f"Классов: {len(split['class_names'])}")
print(f"Train: {len(split['train'])}, validation: {len(split['validation'])}, test: {test['test_size']}")"""),
        md("""## Свёртки и размеры
На вход приходит RGB 96 × 96, на выходе — вектор из 37 логитов. Для геометрического
рецептивного поля обратный проход идёт от одной ячейки последнего блока к входу."""),
        code("""figure("cnn_architecture")
display(pd.DataFrame(architecture["blocks"]))
print("Измеренное поле:", architecture["gradient_field"])
figure("receptive_field")"""),
        md("""## Выбор модели
На каждой ступени использую те же три сида. Прирост сравниваю с большим из двух
выборочных стандартных отклонений. Чекпоинт выбирается по validation macro-F1."""),
        code("""ladder = pd.DataFrame(read("ladder"))
display(ladder[["kind", "aug", "f1_mean", "f1_sd", "accuracy_mean", "gain", "noise", "accepted"]])
print("Финальный запуск:", selection["final"])
figure("learning_curves")"""),
        md("""## Объём train и аугментации
Все варианты в двух исследованиях сравниваются на одном validation. Подмножества
train вложены. В режиме `broken` у снимка закрыто животное, исходная метка сохранена."""),
        code("""studies = read("studies")
display(pd.DataFrame(studies["volume"]))
figure("volume")
display(pd.DataFrame(studies["augmentation"]))
figure("augmentations")"""),
        md("""## Официальный test
Полученные предсказания позволяют перепроверить обе итоговые метрики без повторного
инференса. Строка матрицы ошибок соответствует истинному классу."""),
        code("""predictions = pd.DataFrame(read("test_predictions"))
assert set(predictions["image"]).isdisjoint(
    row["image"] for part in ("train", "validation") for row in split[part]
)
assert len(predictions) == test["test_size"] and predictions["image"].is_unique

def score_from_counts(column):
    cross = pd.crosstab(predictions["target"], predictions[column])
    classes = range(len(split["class_names"]))
    cross = cross.reindex(index=classes, columns=classes, fill_value=0)
    tp = [cross.loc[c, c] for c in classes]
    f1 = (2 * pd.Series(tp) / (cross.sum(axis=0) + cross.sum(axis=1))).fillna(0)
    return sum(tp) / len(predictions), f1.mean()

for name in ("scratch", "final"):
    accuracy, f1 = score_from_counts(name)
    assert abs(accuracy - test["clean"][name]["accuracy"]) < 1e-12
    assert abs(f1 - test["clean"][name]["macro_f1"]) < 1e-12
    print(f"{name}: accuracy = {accuracy:.4f}, macro-F1 = {f1:.4f}")

figure("confusion_matrix")
display(pd.DataFrame(test["errors"]))
figure("frequent_errors")"""),
        md("""## Grad-CAM и проверка фона
В верхней половине галереи 8 верных ответов, в нижней 8 ошибочных. Grad-CAM показывает
области, связанные с логитом предсказанной породы. Оценка с серой маской — отдельная
проверка того, сколько информационных признаков остаётся в животном и фоне."""),
        code("""display(Image(filename=str(root / "demo" / "gradcam.png")))
display(pd.DataFrame(test["background"]).T)"""),
        md("""## Устойчивость и скорость
При каждом уровне искажения обе модели получают одинаковые снимки. Время замерено
на батче из одного изображения с синхронизацией GPU и исключённым временем загрузки."""),
        code("""figure("robustness")
display(pd.DataFrame(test["timings"]).T)"""),
    ]
    doc = nb.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python"},
        },
    )
    path = ROOT / "notebooks" / "HW2_Oxford_Pet.ipynb"
    path.parent.mkdir(exist_ok=True)
    nb.write(doc, path)


if __name__ == "__main__":
    main()
