import torch
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models import efficientnet_b0

from vision_ml.train import train_one_epoch


def test_train_one_epoch_runs():
    x = torch.randn(4, 3, 224, 224)
    y = torch.tensor([0, 1, 0, 1])
    loader = DataLoader(TensorDataset(x, y), batch_size=2)
    model = efficientnet_b0(weights=None)
    model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, 2)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.CrossEntropyLoss()
    avg_loss = train_one_epoch(model, loader, opt, loss_fn, device=torch.device("cpu"))
    assert avg_loss >= 0.0
