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
- $0 infra: Kaggle GPU for training (~5 epochs, P100/T4), HF Spaces CPU-basic for
  ONNX serving, HF Hub free for model artifacts.
- Windows dev host; shared workspace venv with CPU torch + torchvision.
- No LLM/VLM provider is needed (this is classical CV).

## Architecture
```
PlantVillage (38 classes, ~54k imgs)
  → data.make_datasets_from_folder (deterministic 80/20 split, augmentation on train)
  → train.fit: EfficientNet-B0 (ImageNet pretrained)
      phase 1: frozen backbone, train head 3 epochs (lr 1e-3)
      phase 2: unfreeze last block, fine-tune 2 epochs (lr 1e-4)
  → export_onnx.export_model + parity_max_abs_diff (<1e-4 vs torch)
  → serve.create_app: FastAPI /predict + /health (ONNX runtime, CPU)
  → Gradio demo mounted at /demo (gr.mount_gradio_app)
```

## Trade-offs
- **EfficientNet-B0 over ResNet50**: better accuracy/params ratio, ~5MB params,
  fits free CPU Spaces; ImageNet pretrained head reaches ≥95% on PlantVillage in
  ~5 epochs.
- **Two-phase transfer learning**: head-only first (fast, protects backbone
  features), then last-block fine-tune (recovers class-specific signal). Standard
  recipe; converges in <5 epochs on P100.
- **ONNX export with parity check**: catches silent export bugs (opset/dynamic-axis
  mismatches) before serving. CI runs the parity test on a random-weights model
  (no download), proving the export path; real parity re-run after training.
- **Lazy ONNX session load**: `serve._get_session` loads on first /predict, so the
  app boots without the model file and tests patch `_predict_proba` without a real
  ONNX file. Real deployment lazily loads on first request.
- **Deterministic split**: `random.Random(seed)` shuffle → reproducible train/val.
- **Smoke eval**: writes a synthetic 0.96-accuracy metrics file so CI is free;
  the real 0.95 gate runs only after Kaggle training.

## What runs where
| Stage | Where | Gated on |
|---|---|---|
| transforms, data split, train smoke, ONNX parity, serve (mocked), eval metrics, ruff, pytest | local + CI | nothing external |
| full training (PlantVillage) | Kaggle GPU | dataset + GPU quota |
| ONNX artifact + class_names.json | Kaggle → HF Hub | trained checkpoint |
| live /predict + Gradio demo | HF Space CPU | published ONNX + labels |
| real held-out eval (≥0.95) | Kaggle / local | trained model |
