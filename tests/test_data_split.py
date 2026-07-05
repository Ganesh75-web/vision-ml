from pathlib import Path

from vision_ml.data import make_datasets_from_folder


def test_make_datasets_from_folder(tmp_path: Path):
    for cls in ("Apple___healthy", "Apple___Black_rot"):
        d = tmp_path / cls
        d.mkdir(parents=True)
        for i in range(4):
            (d / f"{i}.jpg").write_bytes(b"\xff\xd8\xff" + b"\x00" * 100)
    train_ds, val_ds = make_datasets_from_folder(tmp_path, val_ratio=0.25, seed=42)
    assert len(train_ds) + len(val_ds) == 8
    assert len(val_ds) >= 1


def test_make_datasets_class_names(tmp_path: Path):
    for cls in ("Tomato___healthy", "Tomato___Early_blight"):
        d = tmp_path / cls
        d.mkdir(parents=True)
        (d / "0.jpg").write_bytes(b"\xff\xd8\xff" + b"\x00" * 10)
    train_ds, _ = make_datasets_from_folder(tmp_path, val_ratio=0.5, seed=1)
    classes = train_ds.dataset.classes  # type: ignore[attr-defined]
    assert set(classes) == {"Tomato___healthy", "Tomato___Early_blight"}
