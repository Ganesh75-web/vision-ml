from eval.run_eval import build_report
from vision_ml.eval.metrics import compute_accuracy


def test_compute_accuracy_partial():
    assert compute_accuracy([0, 1, 1], [0, 1, 0]) == 2 / 3


def test_compute_accuracy_perfect():
    assert compute_accuracy([0, 1, 2, 3], [0, 1, 2, 3]) == 1.0


def test_compute_accuracy_empty():
    assert compute_accuracy([], []) == 0.0


def test_build_report_gates_on_the_shipped_model_only():
    official = {"y_true": [0, 0, 1, 1], "y_pred": [0, 0, 1, 0]}
    leaky = {"y_true": [0, 1], "y_pred": [0, 1]}
    runs = {"official_split_full": official, "random_split": leaky}
    report = build_report({"classes": ["a", "b"], "runs": runs})
    assert report["accuracy"] == 0.75
    assert report["pass"] is False
    assert report["runs"]["random_split"]["accuracy"] == 1.0
    assert report["runs"]["official_split_full"]["lowest_recall"] == {"b": 0.5, "a": 1.0}
