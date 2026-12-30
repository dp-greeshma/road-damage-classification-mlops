
FROM python:3.11-slim

WORKDIR /app

RUN pip install --no-cache-dir \
    fastapi \
    "uvicorn[standard]" \
    onnxruntime==1.32.0 \
    numpy \
    pillow \
    python-multipart

COPY app.py .

COPY artifacts/extracted/models/efficientnet_b0.onnx artifacts/extracted/models/efficientnet_b0.onnx

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
