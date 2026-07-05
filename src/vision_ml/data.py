"""PlantVillage ImageFolder dataset + train/val split (deterministic)."""
from __future__ import annotations

import random
from pathlib import Path

from torch.utils.data import Subset
from torchvision.datasets import ImageFolder

from vision_ml.transforms import build_eval_transform, build_train_transform


def make_datasets_from_folder(
    root: Path, val_ratio: float = 0.2, seed: int = 42
) -> tuple[Subset, Subset]:
    """Deterministic train/val split. Train uses augmentation; val uses eval transform."""
    n = len(ImageFolder(root=str(root)))
    idx = list(range(n))
    rng = random.Random(seed)
    rng.shuffle(idx)
    val_n = max(1, int(n * val_ratio))
    val_idx, train_idx = idx[:val_n], idx[val_n:]
    train_ds = Subset(
        ImageFolder(root=str(root), transform=build_train_transform()), train_idx
    )
    val_ds = Subset(
        ImageFolder(root=str(root), transform=build_eval_transform()), val_idx
    )
    return train_ds, val_ds
