"""FastAPI /predict + Gradio demo, mounted together for HF Spaces (CPU)."""
from __future__ import annotations

import json
from pathlib import Path

import gradio as gr
import uvicorn
from PIL import Image

from vision_ml.serve import _predict_proba, create_app
from vision_ml.transforms import build_eval_transform

MODEL = "models/plantvillage_effnet_b0.onnx"
LABELS = "models/class_names.json"

_transform = build_eval_transform()
_labels = json.loads(Path(LABELS).read_text())

api = create_app(MODEL, LABELS)


def gradio_predict(pil_image: Image.Image) -> str:
    if pil_image is None:
        return "Upload a leaf image."
    proba = _predict_proba(MODEL, _transform, pil_image, len(_labels))
    idx = int(proba.argmax())
    return f"{_labels[idx]} ({proba[idx]:.2%})"


demo = gr.Interface(
    fn=gradio_predict,
    inputs=gr.Image(type="pil"),
    outputs="text",
    title="PlantVillage leaf-disease classifier",
)
app = gr.mount_gradio_app(api, demo, path="/demo")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)
