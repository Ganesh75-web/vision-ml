import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from vision_ml.serve import create_app


@patch("vision_ml.serve._predict_proba")
def test_predict_endpoint(mock_pred, tmp_path: Path):
    mock_pred.return_value = np.array([0.01] * 37 + [0.63])
    labels = tmp_path / "class_names.json"
    labels.write_text(json.dumps([f"c{i}" for i in range(38)]))

    app = create_app(model_path="models/x.onnx", labels_path=str(labels))
    client = TestClient(app)
    img = tmp_path / "t.jpg"
    Image.new("RGB", (16, 16), (10, 200, 30)).save(img, format="JPEG")  # valid JPEG
    with img.open("rb") as f:
        r = client.post("/predict", files={"file": ("t.jpg", f, "image/jpeg")})
    assert r.status_code == 200
    body = r.json()
    assert body["label"] == "c37"
    assert body["confidence"] > 0.5


def test_health_endpoint(tmp_path: Path):
    labels = tmp_path / "class_names.json"
    labels.write_text(json.dumps(["a", "b"]))
    app = create_app(model_path="models/x.onnx", labels_path=str(labels))
    client = TestClient(app)
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}
