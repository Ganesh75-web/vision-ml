from PIL import Image

from vision_ml.transforms import build_eval_transform, build_train_transform


def test_eval_transform_output_shape():
    t = build_eval_transform()
    img = Image.new("RGB", (256, 256), (128, 64, 32))
    tensor = t(img)
    assert tuple(tensor.shape) == (3, 224, 224)


def test_train_transform_output_shape():
    t = build_train_transform()
    img = Image.new("RGB", (300, 300), (10, 20, 30))
    tensor = t(img)
    assert tuple(tensor.shape) == (3, 224, 224)
