"""Предсказание породы для одного изображения."""

import argparse
import json

import numpy as np
import torch
from PIL import Image

from pets import ROOT, make_model, normalization, normalize, select_device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("--model", default="final", choices=("final", "scratch"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--top", default=3, type=int)
    args = parser.parse_args()
    weights = ROOT / "weights"
    config = json.loads((weights / "config.json").read_text())
    if not 1 <= args.top <= len(config["class_names"]):
        parser.error("--top вне диапазона")
    device = select_device(args.device)
    model = make_model(config["kinds"][args.model], pretrained=False)
    state = torch.load(
        weights / f"{args.model}.pth", weights_only=True, map_location="cpu"
    )
    model.load_state_dict(state)
    model.to(device).eval()
    with Image.open(args.image) as image:
        size = config["size"]
        array = np.array(
            image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
        )
    x = torch.from_numpy(array).permute(2, 0, 1)[None].float().to(device) / 255
    with torch.inference_mode():
        probabilities = model(normalize(x, normalization(device)))[0].softmax(0)
    values, indices = probabilities.topk(args.top)
    for probability, index in zip(values.tolist(), indices.tolist()):
        print(f"{config['class_names'][index]}\t{probability:.4f}")


if __name__ == "__main__":
    main()
