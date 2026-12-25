# vision-ml — PlantVillage leaf-disease classifier (PyTorch → ONNX)

[![CI](https://github.com/Ganesh75-web/vision-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/Ganesh75-web/vision-ml/actions/workflows/ci.yml)
[![repo](https://img.shields.io/badge/repo-Ganesh75--web%2Fvision--ml-blue)](https://github.com/Ganesh75-web/vision-ml)

EfficientNet-B0 transfer learning on PlantVillage (38 classes, 54,305 photos), exported to
ONNX with a parity check and served through FastAPI `/predict` plus a Gradio demo.

**[Try it in your browser](https://huggingface.co/spaces/wargunashes/leaf-disease-classifier)** ·
[Model on Hugging Face](https://huggingface.co/wargunashes/plantvillage-effnet-b0)

**Result: 98.5% accuracy on 10,709 held-out photos, split so that photos of one leaf stay
together** (95% interval 98.3–98.8%, macro-F1 0.979). Target was 95%.

## Results

| Run | Split | Accuracy | Macro-F1 |
|---|---|---:|---:|
| **Whole network fine-tuned (shipped)** | leaf-grouped | **98.5%** | **0.979** |
| Last block only (original plan) | leaf-grouped | 88.4% | 0.854 |
| Last block only (original plan) | random photos | 87.7% | 0.845 |

All three were planned before any result was seen, and each is a single run with one seed. Full
numbers: [eval/results/metrics.json](eval/results/metrics.json).

**The original recipe failed.** Training the head and only the last block stalled at 88.4%.
Fine-tuning the whole backbone for the same five epochs fixed it.

**The original split shared leaves.** PlantVillage has about five photos of each leaf. A random
photo split put the same leaf in training for 99.5% of the held-out photos that carry a leaf ID.
This repo now uses the dataset author's
[leaf-grouped split](https://huggingface.co/datasets/mohanty/PlantVillage), where that number is
zero. About a quarter of test photos carry no leaf ID, so they could not be checked. I expected the shared leaves to inflate the score. For the original recipe they did not
(87.7% against 88.4%), and I did not test it on the fully fine-tuned model.

**Limits.** PlantVillage photos are single leaves on plain backgrounds, so expect lower accuracy
on field photos; that is untested here. The weakest class is healthy potato: 84% recall on only
32 test photos.

## What it does
Two-phase transfer learning (train the head on a frozen backbone, then fine-tune the whole
network), ONNX export checked against torch on real photos (largest difference 2.7e-5), and a CPU
inference API. Training runs on a Colab GPU; tests cover the pipeline on random weights and tiny
fixtures, with no download.

## Architecture
```
PlantVillage (38 cls)
  → data (author's leaf-grouped 80/20 split + augmentation)
  → train.fit (EfficientNet-B0: head 3 ep → whole network 2 ep)
  → export_onnx (parity <1e-4 vs torch)
  → serve /predict (ONNX runtime CPU) + /demo (Gradio mount)
  → space/ (same ONNX file in the browser, ONNX Runtime Web)
```

## Skills demonstrated (mapped to JD-corpus demand)

| Skill | Demand % (1,483 AI/ML JDs) | Where in this repo |
|---|---|---|
| PyTorch | 11% overall · 17% aiml | `src/vision_ml/train.py`, `transforms.py` |
| computer vision | core ML | EfficientNet-B0 transfer learning |
| transfer learning | DL stack | `src/vision_ml/train.py`: head first, then full fine-tune |
| ONNX / model export | ML engineering | `src/vision_ml/export_onnx.py` |
| ML serving | MLOps | `src/vision_ml/serve.py` (FastAPI + Gradio) |
| eval | ML engineering | `src/vision_ml/eval/`, `eval/run_eval.py` |
| CI/CD · Docker | 13% | `.github/workflows/ci.yml`, `Dockerfile` |

## Run locally
```powershell
pip install -e ".[dev]"
python -m pytest -q                # transforms, data split, train smoke, ONNX parity, serve, metrics
python eval/run_eval.py --smoke    # checks the scorer on made-up data
# Serve (needs trained ONNX + labels under models/):
python app.py                      # FastAPI at :7860, Gradio demo at /demo
```

## Reproduce the training
Needs a signed-in [Colab CLI](https://github.com/googlecolab/google-colab-cli) in Linux or WSL.
```bash
bash colab/run.sh outputs/colab-l4 L4 100        # smoke run, 3 training runs, ONNX export
python eval/run_eval.py --predictions outputs/colab-l4/predictions.json
```
The three runs took 13 minutes of training on an L4 (about 1 compute unit for the session). The
runner stops the GPU when it finishes or fails, and after 100 minutes regardless. Copy
`official_split_full.onnx` to `models/plantvillage_effnet_b0.onnx` to serve it.

## Live demo
`space/` is the static Hugging Face Space and `hub/README.md` is the model card. The page redoes the
Python resize and crop in JavaScript. On 46 test images (40 held-out photos, 6 resized) it gave the
same top label as Python every time, with probabilities within 0.0003.

See `DESIGN.md` and `recipes/vision-plantvillage.yaml`.

## How it was built (agent-driven note)
Built by Claude Code via TDD micro-steps. Local CI exercises the entire pipeline
(transforms → split → train smoke → ONNX parity → serve → metrics) on tiny / random
fixtures with zero downloads; full training runs on a Colab GPU. ONNX session loads
lazily so the serve app boots without the artifact present.
