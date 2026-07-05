FROM python:3.11-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY eval ./eval
COPY app.py ./

RUN pip install --no-cache-dir -e .

# Expects models/plantvillage_effnet_b0.onnx + models/class_names.json at runtime
# (artifact from Kaggle training; download separately or mount).
EXPOSE 7860
CMD ["python", "app.py"]
