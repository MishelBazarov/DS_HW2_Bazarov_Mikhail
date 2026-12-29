"""Загрузка Oxford-IIIT Pet из официального источника через torchvision."""

from pathlib import Path

from torchvision.datasets import OxfordIIITPet

if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    dataset = OxfordIIITPet(root, split="trainval", download=True)
    print(f"Архивы готовы. Официальный trainval: {len(dataset)} снимков.")
