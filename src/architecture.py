"""Таблица размеров CNN и проверка рецептивного поля обратным проходом."""

from xml.etree import ElementTree as ET

import matplotlib.pyplot as plt
import torch

from pets import ROOT, SIZE, ScratchCNN, save_json

plt.switch_backend("Agg")


def inspect():
    model = ScratchCNN().eval()
    jump = rf = 1
    x = torch.ones(1, 3, SIZE, SIZE, requires_grad=True)
    y = x
    table = []
    with torch.no_grad():
        # Положительные фильтры открывают все пути через ReLU, чтобы измерить
        # геометрическую область влияния независимо от случайных весов.
        for block in model.blocks:
            block[0].weight.fill_(0.02)

    for i, block in enumerate(model.blocks, start=1):
        for kernel, stride in ((3, 1), (2, 2)):
            rf += (kernel - 1) * jump
            jump *= stride
        y = block(y)
        table.append(
            {
                "block": f"Блок {i}",
                "output": list(y.shape[1:]),
                "parameters": sum(p.numel() for p in block.parameters()),
                "receptive_field": rf,
                "jump": jump,
            }
        )

    cy, cx = y.shape[-2] // 2, y.shape[-1] // 2
    (gradient,) = torch.autograd.grad(y[0, 0, cy, cx], x)
    support = (gradient[0].abs().sum(0) > 0).numpy()
    yy, xx = support.nonzero()
    measured = [int(yy.max() - yy.min() + 1), int(xx.max() - xx.min() + 1)]
    assert measured == [rf, rf] and support.sum() == rf * rf
    table += [
        {
            "block": "Глобальный average pooling",
            "output": [y.shape[1], 1, 1],
            "parameters": 0,
            "receptive_field": SIZE,
            "jump": None,
        },
        {
            "block": "Линейная голова",
            "output": [model.head.out_features],
            "parameters": sum(p.numel() for p in model.head.parameters()),
            "receptive_field": SIZE,
            "jump": None,
        },
    ]
    return {
        "blocks": table,
        "feature_cell": [cy, cx],
        "gradient_field": measured,
        "parameters": sum(p.numel() for p in model.parameters()),
    }, support


def graph(blocks, destination):
    labels = [("Вход RGB", f"3 × {SIZE} × {SIZE}")]
    labels += [
        (row["block"], " × ".join(map(str, row["output"]))) for row in blocks[:4]
    ]
    labels += [
        ("Усреднение", str(blocks[4]["output"][0])),
        ("Линейный слой", f"{blocks[5]['output'][0]} логитов"),
    ]

    fig, axis = plt.subplots(figsize=(11, 2.2), layout="constrained")
    axis.set(xlim=(-0.55, len(labels) - 0.45), ylim=(0, 1))
    axis.axis("off")
    for x, (title, shape) in enumerate(labels):
        if x:
            axis.annotate(
                "",
                (x - 0.40, 0.62),
                (x - 0.60, 0.62),
                arrowprops={"arrowstyle": "->", "color": "#516773", "lw": 1.4},
            )
        axis.text(
            x,
            0.62,
            f"{title}\n{shape}",
            ha="center",
            va="center",
            fontsize=11,
            linespacing=1.5,
            color="#183B4B",
            bbox={"boxstyle": "round,pad=0.46", "fc": "#E8F4F7", "ec": "#80AAB8"},
        )
    axis.text(
        3,
        0.18,
        "Каждый блок: Conv 3×3 → BatchNorm → ReLU → AvgPool 2×2",
        color="#38525E",
        ha="center",
        va="center",
        fontsize=11,
    )
    fig.savefig(
        destination / "cnn_architecture.png",
        dpi=160,
        facecolor="white",
        bbox_inches="tight",
    )
    plt.close(fig)

    file = ET.Element("mxfile")
    diagram = ET.SubElement(file, "diagram", name="Своя CNN")
    canvas = ET.SubElement(diagram, "mxGraphModel", page="0")
    tree = ET.SubElement(canvas, "root")
    ET.SubElement(tree, "mxCell", id="0")
    ET.SubElement(tree, "mxCell", id="1", parent="0")
    for index, (title, shape) in enumerate(labels):
        key = f"layer-{index}"
        node = ET.SubElement(
            tree,
            "mxCell",
            id=key,
            parent="1",
            vertex="1",
            value=f"{title}<br>{shape}",
            style="rounded=1;whiteSpace=wrap;html=1;fillColor=#E8F4F7;strokeColor=#80AAB8;",
        )
        ET.SubElement(
            node,
            "mxGeometry",
            x=str(35 + index * 159),
            y="55",
            width="130",
            height="64",
            attrib={"as": "geometry"},
        )
        if index:
            edge = ET.SubElement(
                tree,
                "mxCell",
                id=f"arrow-{index}",
                parent="1",
                edge="1",
                source=f"layer-{index - 1}",
                target=key,
                style="html=1;endArrow=block;endFill=1;strokeColor=#516773;",
            )
            ET.SubElement(edge, "mxGeometry", relative="1", attrib={"as": "geometry"})
    caption = ET.SubElement(
        tree,
        "mxCell",
        id="caption",
        parent="1",
        vertex="1",
        value="Каждый блок: Conv 3×3 → BatchNorm → ReLU → AvgPool 2×2",
        style="text;html=1;align=center;verticalAlign=middle;whiteSpace=wrap;",
    )
    ET.SubElement(
        caption,
        "mxGeometry",
        x="190",
        y="135",
        width="730",
        height="34",
        attrib={"as": "geometry"},
    )
    ET.indent(file)
    ET.ElementTree(file).write(
        destination / "cnn_architecture.drawio", encoding="utf-8", xml_declaration=True
    )


def main():
    info, support = inspect()
    output = ROOT / "reports"
    save_json(output / "architecture.json", info)
    fig, ax = plt.subplots(figsize=(4.8, 4.5), layout="constrained")
    ax.imshow(support, cmap="Blues", vmin=0, vmax=1, interpolation="none")
    ax.set(
        title="Входные пиксели, влияющие на одну ячейку блока 4",
        xlabel="Столбец входа (px)",
        ylabel="Строка входа (px)",
    )
    yy, xx = support.nonzero()
    field = " × ".join(map(str, info["gradient_field"]))
    ax.text(
        xx.mean(),
        yy.mean(),
        field,
        ha="center",
        va="center",
        color="white",
        fontsize=13,
    )
    path = output / "figures" / "receptive_field.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    graph(info["blocks"], path.parent)


if __name__ == "__main__":
    main()
