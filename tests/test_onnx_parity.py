import onnxruntime as ort
import torch
from torchvision.models import efficientnet_b0

from vision_ml.export_onnx import export_model, parity_max_abs_diff


def test_onnx_parity_under_1e4(tmp_path):
    model = efficientnet_b0(weights=None)
    model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, 38)
    model.eval()
    onnx_path = tmp_path / "m.onnx"
    export_model(model, onnx_path, num_classes=38)
    # Must survive being moved on its own (no external weights file).
    onnx_path = onnx_path.rename(tmp_path / "moved.onnx")
    assert [p.name for p in tmp_path.iterdir()] == ["moved.onnx"]
    x = torch.randn(1, 3, 224, 224)
    diff = parity_max_abs_diff(model, str(onnx_path), x)
    assert diff < 1e-4
    # Sanity: the session loads on CPU.
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    assert sess.get_outputs()[0].name == "logits"
