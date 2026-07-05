# BLOCKERS — vision-ml

External / manual steps. Local code, all 11 tests, ONNX parity, eval smoke,
Dockerfile, and CI config are complete and green.

## 1. PlantVillage training (Kaggle GPU)
- **Blocked on**: Kaggle dataset download + GPU quota (P100/T4, ~5 epochs ~30-60 min).
- **What's ready**: `recipes/vision-plantvillage.yaml`, `src/vision_ml/train.py`
  (fit + build_model + unfreeze_last_block), `src/vision_ml/data.py`,
  `src/vision_ml/export_onnx.py`.
- **To run**: `kaggle datasets download -d abdallahalidev/plantvillage-dataset -p data --unzip`
  then `python -c "from vision_ml.train import fit; fit('data/PlantVillage', 'outputs')"`.
  Export: `python -c "from vision_ml.export_onnx import export_model; ..."`.

## 2. ONNX artifact + class_names.json
- **Blocked on**: trained checkpoint from step 1.
- **Targets**: `models/plantvillage_effnet_b0.onnx`, `models/class_names.json`
  (gitignored — publish to HF Hub `vardh/plantvillage-effnet-b0`).

## 3. HF Space deploy
- **Blocked on**: `HF_TOKEN` + published ONNX from step 2.
- **What's ready**: `app.py` (FastAPI + Gradio mount), `src/vision_ml/serve.py`, `Dockerfile`.

## 4. Real held-out eval (≥ 0.95)
- **Blocked on**: trained model.
- **What's ready**: `eval/run_eval.py` (live mode reads `eval/results/metrics.json`),
  `src/vision_ml/eval/metrics.py`. Smoke writes a synthetic 0.96 metrics file.

## 5. GitHub repo
- **To run**: `gh repo create vardh/vision-ml --public --source . --push` + secrets.
