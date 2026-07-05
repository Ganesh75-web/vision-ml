"""EfficientNet-B0 transfer-learning training loop (head-only then last-block fine-tune)."""
from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0


def train_one_epoch(
    model, loader: DataLoader, optimizer, loss_fn, device: torch.device
) -> float:
    model.train()
    total_loss = 0.0
    n = 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        logits = model(xb)
        loss = loss_fn(logits, yb)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * xb.size(0)
        n += xb.size(0)
    return total_loss / max(n, 1)


def build_model(num_classes: int, freeze_backbone: bool = True):
    model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
    if freeze_backbone:
        for p in model.features.parameters():
            p.requires_grad = False
    in_features = model.classifier[1].in_features
    model.classifier[1] = torch.nn.Linear(in_features, num_classes)
    return model


def unfreeze_last_block(model) -> None:
    for p in model.features[-1].parameters():
        p.requires_grad = True


def fit(
    data_root: str,
    out_dir: str,
    head_epochs: int = 3,
    finetune_epochs: int = 2,
    batch_size: int = 32,
    lr_head: float = 1e-3,
    lr_finetune: float = 1e-4,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> str:
    from vision_ml.data import make_datasets_from_folder

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ds, _val_ds = make_datasets_from_folder(
        Path(data_root), val_ratio=val_ratio, seed=seed
    )
    num_classes = len(train_ds.dataset.classes)  # type: ignore[attr-defined]
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=2
    )
    model = build_model(num_classes, freeze_backbone=True).to(device)
    opt = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=lr_head
    )
    loss_fn = torch.nn.CrossEntropyLoss()

    for _ in range(head_epochs):
        train_one_epoch(model, train_loader, opt, loss_fn, device)

    unfreeze_last_block(model)
    opt = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=lr_finetune
    )
    for _ in range(finetune_epochs):
        train_one_epoch(model, train_loader, opt, loss_fn, device)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ckpt = out / "effnet_b0_plantvillage.pt"
    torch.save(
        {"model": model.state_dict(), "classes": train_ds.dataset.classes}, ckpt  # type: ignore
    )
    return str(ckpt)
