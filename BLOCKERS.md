# Status — vision-ml

**2026-12-24: trained and evaluated. Not published.** The Kaggle GPU block was cleared by training
on Colab. Held-out accuracy is 98.5% against a 95% gate; see [README](README.md#results).

## Left to do
1. **Publish the model.** Needs `HF_TOKEN`. Upload `models/plantvillage_effnet_b0.onnx` and
   `models/class_names.json` to HF Hub (`wargunashes/plantvillage-effnet-b0`).
2. **Deploy the Space** (`wargunashes/vision-ml`) from `app.py`, after step 1. `app.py` reads both
   files from `models/`; the ONNX file is gitignored, so the Space has to fetch it.

## Known issue
- GitHub Actions did not run on this account when last checked (2026-07-06), so the CI badge may
  show "no status".
