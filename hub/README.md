---
library_name: onnx
pipeline_tag: image-classification
datasets:
  - mohanty/PlantVillage
metrics:
  - accuracy
  - f1
tags:
  - efficientnet
  - plant-disease
---

# PlantVillage EfficientNet-B0 (ONNX)

Classifies a leaf photo into 38 crop and disease labels.
[Try it in your browser](https://huggingface.co/spaces/wargunashes/leaf-disease-classifier) ·
[Code and training](https://github.com/Ganesh75-web/vision-ml)

## Results

**98.5% accuracy, 0.979 macro-F1** on 10,709 held-out photos, using the dataset author's split,
which keeps photos of the same leaf together. One training run, one seed.

## Use

Input `input`: float32 `[batch, 3, 224, 224]`, RGB. Resize the shorter side to 256, center-crop to
224, scale to 0–1, then normalise with mean `[0.485, 0.456, 0.406]` and std
`[0.229, 0.224, 0.225]`. Output `logits`: `[batch, 38]`, in the order of `class_names.json`.

```python
import json
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from PIL import Image

repo = "wargunashes/plantvillage-effnet-b0"
session = ort.InferenceSession(hf_hub_download(repo, "plantvillage_effnet_b0.onnx"))
classes = json.load(open(hf_hub_download(repo, "class_names.json")))

img = Image.open("leaf.jpg").convert("RGB")
scale = 256 / min(img.size)
img = img.resize((int(img.width * scale), int(img.height * scale)), Image.BILINEAR)
left, top = (img.width - 224) // 2, (img.height - 224) // 2
x = np.asarray(img.crop((left, top, left + 224, top + 224)), dtype=np.float32) / 255
x = (x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
logits = session.run(None, {"input": x.transpose(2, 0, 1)[None].astype(np.float32)})[0][0]
print(classes[logits.argmax()])
```

## Limits

- Trained on single leaves against plain backgrounds. Field photos are untested; expect lower
  accuracy.
- Always returns one of 38 labels, even for photos that are not leaves.
- Weakest class: healthy potato, 84% recall on 32 test photos.
- Not for treatment decisions.

## Training

ImageNet-pretrained EfficientNet-B0: 3 epochs on the head, then 2 on the whole network. Trained on
[PlantVillage](https://huggingface.co/datasets/mohanty/PlantVillage) (Mohanty, Hughes and Salathé,
2016), which is shared under CC BY-SA 3.0.
