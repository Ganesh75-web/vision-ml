# BLOCKERS — vision-ml

**Status (2026-07-06): GATED on Kaggle GPU.** GitHub repo is published; the
training → ONNX → HF Hub → Space → live-eval chain depends on a GPU-trained
checkpoint, and the Kaggle account has **no GPU available** right now
(account-wide quota/access). Per the execution contract ("stop and report if
credentials/quota block the step"), this project is parked until Kaggle GPU
quota resets / GPU access is enabled.

## Resume checklist — do NOT start until ALL preconditions hold
1. **GPU.** Re-run the probe kernel `ganeshvardhineedi/gpu-quota-probe`
   (`enable_gpu: true`). Proceed **only** if `torch` reports a CUDA build AND
   `cuda_available: true` (`device_count > 0`, `nvidia-smi` present). If it still
   reports `torch 2.10.0+cpu` / `cuda_available: false`, stop — no GPU was granted.
   Same Kaggle account/quota as `lora-finetune`.
2. **`HF_TOKEN`.** Present in the session (`$env:HF_TOKEN = "hf_..."`) AND set as
   the `HF_TOKEN` GitHub secret on this repo. Needed only for ONNX publish + Space
   deploy (steps 2-3 below), which are downstream of the GPU block.
3. **Then run, in order:** train EfficientNet-B0 on PlantVillage → export ONNX +
   `class_names.json` → publish ONNX to HF Hub `wargunashes/plantvillage-effnet-b0`
   → deploy Space `wargunashes/vision-ml` → run the real held-out eval.
   **Pass gate — NOT weakened: accuracy ≥ 0.95.** No fake/CPU training; the smoke
   eval writes a synthetic `0.96` metrics file by design — the live gate reads the
   real `eval/results/metrics.json`.

## Live GPU probe (2026-07-06) — the gating finding
Same root cause as `lora-finetune` (one Kaggle account, one GPU quota). The
private probe kernel `ganeshvardhineedi/gpu-quota-probe` (`enable_gpu: true`)
returned:

```
GPU_VERDICT_JSON {"torch": "2.10.0+cpu", "cuda_built": null,
                  "cuda_available": false, "device_count": 0,
                  "gpu_name": "NONE", "nvidia_smi_present": false}
```

Kaggle ran the GPU-requested kernel on a **CPU-only** image — i.e. no GPU was
granted. EfficientNet-B0 two-phase training on 54k images is impractical on CPU,
so the training step is currently unrunnable. Auth itself works (`KAGGLE_API_TOKEN`
/ `~/.kaggle/access_token`, user `ganeshvardhineedi`); the block is **GPU
allocation, not credentials**.

## Completed (non-GPU) deliverable
| Step | Result |
| --- | --- |
| GitHub repo | https://github.com/vardhineediganesh877-ui/vision-ml (public, default branch `main`) |
| Local code | train/fit, data split, ONNX export + parity, FastAPI+Gradio serve, eval harness, 11 tests — all green |

## Remaining steps (all gated on Kaggle GPU)
1. **PlantVillage training (Kaggle GPU).** Blocked on Kaggle GPU quota/access.
   Ready: `recipes/vision-plantvillage.yaml`, `src/vision_ml/train.py`
   (fit + build_model + unfreeze_last_block), `src/vision_ml/data.py`,
   `src/vision_ml/export_onnx.py`. To run when GPU available:
   `kaggle datasets download -d abdallahalidev/plantvillage-dataset -p data --unzip`
   then `python -c "from vision_ml.train import fit; fit('data/PlantVillage','outputs')"`.
2. **ONNX artifact + class_names.json.** Blocked on checkpoint from step 1.
   Targets: `models/plantvillage_effnet_b0.onnx`, `models/class_names.json`
   (gitignored — publish to HF Hub `wargunashes/plantvillage-effnet-b0`).
3. **HF Space deploy.** Blocked on `HF_TOKEN` (not in this session's env;
   deferred — downstream of GPU) + published ONNX from step 2. `app.py` (FastAPI
   + Gradio mount), `src/vision_ml/serve.py`, `Dockerfile` ready. Target Space:
   `wargunashes/vision-ml`.
4. **Real held-out eval (≥ 0.95).** Blocked on trained model. `eval/run_eval.py`
   (live mode reads `eval/results/metrics.json`), `src/vision_ml/eval/metrics.py`
   ready; smoke writes a synthetic 0.96 metrics file. **Pass gate: accuracy
   ≥ 0.95 (NOT weakened).**

## External caveats (same as other portfolio projects)
- **GitHub Actions does not trigger** on `vardhineediganesh877-ui` (account-level):
  the `ci` workflow is `active`/enabled, but pushes produce 0 runs. The CI badge
  will show "no status". Not fixable from project code.
- `forge` not built; manual `git`/`gh`/Kaggle path used (see `plan/FORGE-STRATEGY.md`).
