"""Train and score the PlantVillage classifier on a Colab GPU (run by ``colab/run.sh``).

Three runs, all scored on held-out photos:
  official_split_full the shipped model: author's leaf-grouped split, whole backbone fine-tuned
  official_split      same split, only the last block fine-tuned (the original recipe)
  random_split        the original recipe on a random photo split, which shares leaves
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import zipfile
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download

sys.path.insert(0, str(Path(__file__).parent / "src"))
from vision_ml.data import LeafPhotos, class_of, read_split  # noqa: E402
from vision_ml.export_onnx import export_model, parity_max_abs_diff  # noqa: E402
from vision_ml.train import fit, predict  # noqa: E402
from vision_ml.transforms import build_eval_transform, build_train_transform  # noqa: E402

REPO = "mohanty/PlantVillage"
SEED = 42

parser = argparse.ArgumentParser()
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--smoke", action="store_true", help="few photos per run: checks the plumbing")
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
workers = os.cpu_count() or 2
device = torch.device("cuda")
torch.backends.cudnn.benchmark = True


def fetch(name: str) -> str:
    return hf_hub_download(REPO, name, repo_type="dataset")


root = Path("/content/plantvillage")
if not (root / "READY").exists():
    with zipfile.ZipFile(fetch("data.zip")) as z:
        z.extractall(root, [n for n in z.namelist() if "raw/color/" in n])
    (root / "READY").touch()
train = read_split(Path(fetch("splits/color_train.txt")))
test = read_split(Path(fetch("splits/color_test.txt")))
base = next(p for p in (root, *root.iterdir()) if (p / train[0]).exists())
classes = sorted({class_of(p) for p in train + test})
print(f"{len(train)} train, {len(test)} test, {len(classes)} classes, {workers} workers")

everything = sorted(train + test)
random.Random(SEED).shuffle(everything)
splits = {
    "official_split": (train, test, "last_block"),
    "official_split_full": (train, test, "all"),
    "random_split": (everything[len(test) :], everything[: len(test)], "last_block"),
}

runs, models, seconds = {}, {}, {}
for name, (tr, te, unfreeze) in splits.items():
    if args.smoke:
        tr, te = random.Random(SEED).sample(tr, 256), random.Random(SEED).sample(te, 128)
    print(f"== {name}", flush=True)
    torch.manual_seed(SEED)
    start = time.time()
    epochs = (1, 1) if args.smoke else (3, 2)
    train_ds = LeafPhotos(base, tr, classes, build_train_transform())
    test_ds = LeafPhotos(base, te, classes, build_eval_transform())
    model = fit(train_ds, len(classes), device, *epochs, unfreeze=unfreeze, num_workers=workers)
    y_pred = predict(model, test_ds, device, workers)
    accuracy = sum(a == b for a, b in zip(test_ds.targets, y_pred)) / len(te)
    seconds[name] = round(time.time() - start)
    print(f"{name}: accuracy {accuracy:.4f} in {seconds[name]}s", flush=True)
    runs[name] = {"y_true": test_ds.targets, "y_pred": y_pred}
    models[name] = model.cpu()
    torch.save(model.state_dict(), args.out / f"{name}.pt")

# Real photos, not noise: parity has to hold on the inputs the model will actually see.
sample = LeafPhotos(base, random.Random(SEED).sample(test, 32), classes, build_eval_transform())
batch = torch.stack([sample[i][0] for i in range(len(sample))])
parity = {}
for name in ("official_split", "official_split_full"):
    path = args.out / f"{name}.onnx"
    export_model(models[name], path, len(classes))
    parity[name] = parity_max_abs_diff(models[name], str(path), batch)
    print(f"{name}: ONNX max diff {parity[name]:.2e}")

(args.out / "class_names.json").write_text(json.dumps(classes), encoding="utf-8")
(args.out / "predictions.json").write_text(json.dumps({"classes": classes, "runs": runs}))
info = {
    "gpu": torch.cuda.get_device_name(0),
    "torch": torch.__version__,
    "seconds": seconds,
    "onnx_max_abs_diff": parity,
}
(args.out / "run.json").write_text(json.dumps(info, indent=2))
print("ALL DONE")
