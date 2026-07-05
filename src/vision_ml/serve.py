"""FastAPI /predict for the PlantVillage ONNX classifier.

Session loads lazily on first /predict (so the app boots without the model file
present; tests patch ``_predict_proba`` and never touch a real session).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, UploadFile
from PIL import Image

from vision_ml.transforms import build_eval_transform

_SESSIONS: dict[str, ort.InferenceSession] = {}


def _get_session(model_path: str) -> ort.InferenceSession:
    if model_path not in _SESSIONS:
        _SESSIONS[model_path] = ort.InferenceSession(
            model_path, providers=["CPUExecutionProvider"]
        )
    return _SESSIONS[model_path]


def _load_labels(path: Path) -> list[str]:
    return json.loads(path.read_text())


def _predict_proba(
    model_path: str, transform, image: Image.Image, n_classes: int
) -> np.ndarray:
    """Run the ONNX session + softmax. Patchable in tests."""
    session = _get_session(model_path)
    tensor = transform(image).unsqueeze(0).numpy()
    logits = session.run(None, {"input": tensor})[0][0]
    exp = np.exp(logits - logits.max())
    return exp / exp.sum()


def create_app(model_path: str, labels_path: str) -> FastAPI:
    app = FastAPI(title="PlantVillage classifier")
    labels = _load_labels(Path(labels_path))
    transform = build_eval_transform()

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/predict")
    async def predict(file: UploadFile = File(...)):
        img = Image.open(file.file).convert("RGB")
        proba = _predict_proba(model_path, transform, img, len(labels))
        idx = int(proba.argmax())
        top5_idx = np.argsort(proba)[::-1][:5]
        top5 = [
            {"label": labels[int(i)], "confidence": float(proba[int(i)])} for i in top5_idx
        ]
        return {"label": labels[idx], "confidence": float(proba[idx]), "top5": top5}

    return app
