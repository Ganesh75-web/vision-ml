from pathlib import Path

import pytest
from PIL import Image

from vision_ml.data import LeafPhotos, read_split


def test_read_split_skips_blank_lines(tmp_path: Path):
    listing = tmp_path / "train.txt"
    listing.write_text("raw/color/A___x/1.JPG\n\nraw/color/B___y/2.JPG\n", encoding="utf-8")
    assert read_split(listing) == ["raw/color/A___x/1.JPG", "raw/color/B___y/2.JPG"]


def test_leaf_photos_loads_images_with_labels_from_folder(tmp_path: Path):
    photos = ["raw/color/Tomato___healthy/a b.JPG", "raw/color/Apple___scab/c.JPG"]
    for photo in photos:
        (tmp_path / photo).parent.mkdir(parents=True)
        Image.new("RGB", (8, 6)).save(tmp_path / photo)
    ds = LeafPhotos(tmp_path, photos, ["Apple___scab", "Tomato___healthy"], lambda im: im.size)
    assert [ds[i] for i in range(len(ds))] == [((8, 6), 1), ((8, 6), 0)]


def test_leaf_photos_rejects_unknown_class(tmp_path: Path):
    with pytest.raises(KeyError):
        LeafPhotos(tmp_path, ["raw/color/Kiwi___x/1.JPG"], ["Apple___scab"], lambda im: im)
