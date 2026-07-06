# vision-ml — PlantVillage leaf-disease classifier (PyTorch → ONNX)

[![CI](https://github.com/vardhineediganesh877-ui/vision-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/vardhineediganesh877-ui/vision-ml/actions/workflows/ci.yml)
[![repo](https://img.shields.io/badge/repo-vardhineediganesh877--ui%2Fvision--ml-blue)](https://github.com/vardhineediganesh877-ui/vision-ml)
[![HF Space](https://img.shields.io/badge/%F0%9F%A4%97%20Space-blocked%20(Kaggle%20GPU%20quota)-lightgrey)](https://huggingface.co/spaces/wargunashes/vision-ml)

EfficientNet-B0 transfer learning on PlantVillage (38 classes, ~54k images),
exported to ONNX with a parity check, served via FastAPI `/predict` + a Gradio
demo tab. Target: held-out accuracy ≥ 0.95.

> **Status:** code, tests, ONNX parity, eval harness, and the GitHub repo are
> complete. The training → ONNX publish → live-eval chain is **gated on Kaggle
> GPU**: the account-wide GPU quota is currently unavailable (same root cause as
> `lora-finetune`; a 2026-07-06 `enable_gpu:true` probe returned `torch
> 2.10.0+cpu`, `cuda_available:false`). See [`BLOCKERS.md`](BLOCKERS.md).

## What it does
Two-phase transfer learning (frozen-backbone head training, then last-block
fine-tune), ONNX export validated against torch outputs (<1e-4 diff), and a CPU
inference API. Training runs on Kaggle GPU; local CI covers the full pipeline on
random-weights / tiny fixtures (no download).

## Architecture
```
PlantVillage (38 cls)
  → data (deterministic 80/20 split + augmentation)
  → train.fit (EfficientNet-B0: head 3 ep → last-block 2 ep)
  → export_onnx (parity <1e-4 vs torch)
  → serve /predict (ONNX runtime CPU) + /demo (Gradio mount)
```

## Skills demonstrated (mapped to JD-corpus demand)

| Skill | Demand % (1,483 AI/ML JDs) | Where in this repo |
|---|---|---|
| PyTorch | 11% overall · 17% aiml | `src/vision_ml/train.py`, `transforms.py` |
| computer vision | core ML | EfficientNet-B0 transfer learning |
| transfer learning | DL stack | frozen-backbone + last-block fine-tune |
| ONNX / model export | ML engineering | `src/vision_ml/export_onnx.py` |
| ML serving | MLOps | `src/vision_ml/serve.py` (FastAPI + Gradio) |
| eval | ML engineering | `src/vision_ml/eval/`, `eval/run_eval.py` |
| CI/CD · Docker | 13% | `.github/workflows/ci.yml`, `Dockerfile` |

## Eval results
Pass gate: held-out **accuracy ≥ 0.95**. See
[eval/results/metrics.json](eval/results/metrics.json) (smoke currently; live
numbers land after the Kaggle training run).

## Run locally
```powershell
pip install -e ".[dev]"
python -m pytest -q                # transforms, data split, train smoke, ONNX parity, serve, metrics
python eval/run_eval.py --smoke    # synthetic metrics, zero spend
# Serve (needs trained ONNX + labels under models/):
python app.py                      # FastAPI at :7860, Gradio demo at /demo
```

## Training (Kaggle GPU — manual)
```powershell
kaggle datasets download -d abdallahalidev/plantvillage-dataset -p data --unzip
# forge is NOT built — run the Kaggle notebook cells in the plan (recipes/vision-plantvillage.yaml)
# export ONNX + class_names.json -> publish to HF Hub
```
See `DESIGN.md` and `recipes/vision-plantvillage.yaml`.

## How it was built (agent-driven note)
Built by Claude Code via TDD micro-steps. Local CI exercises the entire pipeline
(transforms → split → train smoke → ONNX parity → serve → metrics) on tiny / random
fixtures with zero downloads; full training runs on Kaggle GPU. ONNX session loads
lazily so the serve app boots without the artifact present.
