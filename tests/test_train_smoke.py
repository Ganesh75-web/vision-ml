import torch
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models import efficientnet_b0

from vision_ml.train import fit, predict, train_one_epoch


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


def test_fit_unfreezes_requested_layers_and_predicts(monkeypatch):
    monkeypatch.setattr("vision_ml.train.efficientnet_b0", lambda weights: efficientnet_b0())
    ds = TensorDataset(torch.randn(4, 3, 64, 64), torch.tensor([0, 1, 2, 0]))
    cpu = torch.device("cpu")
    for unfreeze, first_layer_trains in (("last_block", False), ("all", True)):
        model = fit(ds, 3, cpu, 1, 1, batch_size=2, unfreeze=unfreeze, num_workers=0)
        assert model.features[0][0].weight.requires_grad is first_layer_trains
        assert model.features[-1][0].weight.requires_grad is True
    preds = predict(model, ds, cpu, num_workers=0)
    assert len(preds) == 4 and set(preds) <= {0, 1, 2}
