"""Eval runner: scores held-out predictions and gates on accuracy >= 0.95.

Live mode scores the predictions written by ``colab/train.py``. Smoke mode scores a tiny made-up
set (no model, CI-free) and writes to a separate file, so it can never pass for a real result.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from sklearn.metrics import f1_score, recall_score

from vision_ml.eval.metrics import compute_accuracy

THRESHOLD = 0.95
RESULTS = Path(__file__).parent / "results"
SMOKE = {
    "classes": ["a", "b"],
    "runs": {"official_split_full": {"y_true": [0, 1], "y_pred": [0, 1]}},
}
HEADLINE = "official_split_full"


def score(y_true: list[int], y_pred: list[int], classes: list[str]) -> dict:
    labels = list(range(len(classes)))
    recalls = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    worst = sorted(zip(recalls.tolist(), classes))[:5]
    macro_f1 = f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    return {
        "accuracy": round(compute_accuracy(y_true, y_pred), 4),
        "macro_f1": round(float(macro_f1), 4),
        "n_samples": len(y_true),
        "lowest_recall": {name: round(recall, 4) for recall, name in worst},
    }


def build_report(predictions: dict) -> dict:
    classes = predictions["classes"]
    runs = {k: score(r["y_true"], r["y_pred"], classes) for k, r in predictions["runs"].items()}
    accuracy = runs[HEADLINE]["accuracy"]
    return {
        "accuracy": accuracy,
        "macro_f1": runs[HEADLINE]["macro_f1"],
        "n_classes": len(classes),
        "pass": accuracy >= THRESHOLD,
        "runs": runs,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--predictions", type=Path)
    args = parser.parse_args()

    source = SMOKE if args.smoke else json.loads(args.predictions.read_text(encoding="utf-8"))
    report = {**build_report(source), "smoke": args.smoke}
    out = RESULTS / ("metrics.smoke.json" if args.smoke else "metrics.json")
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
