"""PlantVillage datasets built from explicit file lists.

PlantVillage holds ~5 photos of each leaf, so a random photo split puts the same leaf on both
sides (99.5% of checkable held-out photos) and stops testing on unseen leaves. Use the dataset
author's leaf-grouped lists: https://huggingface.co/datasets/mohanty/PlantVillage (``splits/``).
"""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from torch.utils.data import Dataset
from torchvision.datasets.folder import default_loader


def read_split(path: Path) -> list[str]:
    """Read a split file: one ``raw/color/<class>/<photo>`` path per line."""
    return [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def class_of(photo: str) -> str:
    return photo.split("/")[-2]


class LeafPhotos(Dataset):
    """Photos listed in ``photos``, labelled by their folder's position in ``classes``."""

    def __init__(self, root: Path, photos: list[str], classes: list[str], transform: Callable):
        self.root = root
        self.photos = photos
        self.classes = classes
        self.transform = transform
        index = {name: i for i, name in enumerate(classes)}
        self.targets = [index[class_of(p)] for p in photos]

    def __len__(self) -> int:
        return len(self.photos)

    def __getitem__(self, i: int):
        return self.transform(default_loader(str(self.root / self.photos[i]))), self.targets[i]
