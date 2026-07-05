"""ONNX export + torch/onnxruntime parity check."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch


def export_model(
    model: torch.nn.Module, out_path: Path, num_classes: int, opset: int = 17
) -> None:
    model.eval()
    dummy = torch.randn(1, 3, 224, 224)
    torch.onnx.export(
        model,
        dummy,
        str(out_path),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=opset,
    )


def parity_max_abs_diff(
    model: torch.nn.Module, onnx_path: str, x: torch.Tensor
) -> float:
    model.eval()
    with torch.no_grad():
        torch_out = model(x).numpy()
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {"input": x.numpy()})[0]
    return float(np.max(np.abs(torch_out - ort_out)))
