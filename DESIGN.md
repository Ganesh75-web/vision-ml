# vision-ml — system design

## Problem
Recruiters want evidence of classical CV / deep learning: a real image classifier
with transfer learning, an ONNX export with a parity check, and a served API —
not a pretrained-model wrapper.

## Task
Input: a leaf image.
Output: one of 38 PlantVillage classes (disease / healthy) + confidence.
Metric: top-1 accuracy on a held-out split (≥ 0.95).

## Constraints
- Low-cost infra: Colab L4 for training (5 epochs, ~1 compute unit), HF Hub for the model, and a
  free static HF Space that runs it in the visitor's browser.
- Windows dev host; shared workspace venv with CPU torch + torchvision.
- No LLM/VLM provider is needed (this is classical CV).

## Architecture
```
PlantVillage (38 classes, ~54k imgs)
  → data.LeafPhotos (dataset author's leaf-grouped 80/20 split, augmentation on train)
  → train.fit: EfficientNet-B0 (ImageNet pretrained)
      phase 1: frozen backbone, train head 3 epochs (lr 1e-3)
      phase 2: unfreeze the whole network, fine-tune 2 epochs (lr 1e-4)
  → export_onnx.export_model + parity_max_abs_diff (<1e-4 vs torch)
  → serve.create_app: FastAPI /predict + /health (ONNX runtime, CPU)
  → Gradio demo mounted at /demo (gr.mount_gradio_app)
```

## Trade-offs
- **EfficientNet-B0 over ResNet50**: better accuracy/params ratio, ~5MB params,
  fits free CPU Spaces; reaches 98.5% on the leaf-grouped test split in 5 epochs.
- **Two-phase transfer learning**: head-only first (fast, protects backbone
  features), then the whole network at a lower learning rate. The first design
  fine-tuned only the last block and stalled at 88.4%.
- **ONNX export with parity check**: catches silent export bugs (opset/dynamic-axis
  mismatches) before serving. CI runs the parity test on a random-weights model
  (no download), proving the export path; real parity re-run after training.
- **Lazy ONNX session load**: `serve._get_session` loads on first /predict, so the
  app boots without the model file and tests patch `_predict_proba` without a real
  ONNX file. Real deployment lazily loads on first request.
- **Leaf-grouped split**: PlantVillage has ~5 photos per leaf, so a random photo split
  tests on leaves the model trained on. The author's published lists avoid that.
- **Smoke eval**: scores made-up data into a separate, gitignored file, so it can never
  stand in for the real 0.95 gate in `eval/results/metrics.json`.

## What runs where
| Stage | Where | Gated on |
|---|---|---|
| transforms, data split, train smoke, ONNX parity, serve (mocked), eval metrics, ruff, pytest | local + CI | nothing external |
| full training (PlantVillage) | Colab GPU | compute units |
| ONNX artifact + class_names.json | Colab → HF Hub | `HF_TOKEN` |
| live demo (`space/`) | visitor's browser, static HF Space | published ONNX + labels |
| /predict + Gradio demo (`app.py`) | local / Docker | ONNX + labels in `models/` |
| real held-out eval (≥0.95) | local | predictions from the Colab run |
