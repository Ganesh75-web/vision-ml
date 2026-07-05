from vision_ml.eval.metrics import compute_accuracy


def test_compute_accuracy_partial():
    assert compute_accuracy([0, 1, 1], [0, 1, 0]) == 2 / 3


def test_compute_accuracy_perfect():
    assert compute_accuracy([0, 1, 2, 3], [0, 1, 2, 3]) == 1.0


def test_compute_accuracy_empty():
    assert compute_accuracy([], []) == 0.0
