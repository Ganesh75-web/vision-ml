---
title: Leaf Disease Classifier
emoji: 🍃
colorFrom: green
colorTo: gray
sdk: static
app_file: index.html
short_description: Spot 26 crop diseases from a leaf photo, in your browser
models:
  - wargunashes/plantvillage-effnet-b0
datasets:
  - mohanty/PlantVillage
---

Names the crop and disease in a leaf photo. The model runs in your browser with ONNX Runtime Web,
so photos are never uploaded.

- **Model:** [wargunashes/plantvillage-effnet-b0](https://huggingface.co/wargunashes/plantvillage-effnet-b0)
- **Code, training and full results:** [Ganesh75-web/vision-ml](https://github.com/Ganesh75-web/vision-ml)

Example photos are from [PlantVillage](https://huggingface.co/datasets/mohanty/PlantVillage)
(Mohanty, Hughes and Salathé, 2016), CC BY-SA 3.0.
