
# AI-Powered Road Damage Classification and Monitoring

An end-to-end deep learning and MLOps project that classifies road damage using EfficientNet-B0 and deploys predictions through FastAPI and Docker.

## Project Overview

This project uses the RDD2022 India dataset to classify road damage into four categories:

1. Alligator Crack
2. Longitudinal Crack
3. Other Surface Damage
4. Transverse Crack

## Model Performance

| Metric | HOG + SVM | EfficientNet-B0 |
|---|---:|---:|
| Accuracy | 67.31% | 89.72% |
| Macro Precision | 56.09% | 87.12% |
| Macro Recall | 54.35% | 86.11% |
| Macro F1 | 54.66% | 86.51% |

EfficientNet-B0 achieved a 31.85 percentage-point improvement in macro F1 over the HOG + SVM baseline.

## Technology Stack

- Python
- PyTorch
- EfficientNet-B0
- ONNX Runtime
- FastAPI
- Docker and Docker Compose
- MLflow
- Evidently
- Scikit-learn
- Pytest
- GitHub Actions

## Key Features

- Road damage image classification
- HOG + SVM baseline comparison
- Transfer learning with EfficientNet-B0
- Grad-CAM explainability
- ONNX model export and CPU optimisation
- MLflow experiment tracking and model registry
- Data drift monitoring with Evidently
- REST API for single and batch predictions
- Docker containerisation
- Automated API tests and CI workflow

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Check API and model health |
| POST | `/predict` | Predict one road image |
| POST | `/predict/batch` | Predict multiple images |
| GET | `/model-info` | View model information |

## Run Locally

Install dependencies:

```bash
pip install -r requirements.txt
```

Start the API:

```bash
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Open Swagger documentation:

`http://127.0.0.1:8000/docs`

## Run with Docker

Build and start:

```bash
docker compose up -d --build
```

Open:

`http://127.0.0.1:8001/docs`

Stop the container:

```bash
docker compose down
```

## Model Deployment

The EfficientNet-B0 model is exported to ONNX and served using ONNX Runtime.

- Input size: 224 × 224
- Classes: 4
- Test accuracy: 89.72%
- Test macro F1: 86.51%
- CPU benchmark: ONNX was approximately 3.16× faster than PyTorch in the measured environment.

## Monitoring

Evidently is used to demonstrate class-label distribution drift using a simulated production dataset. This is a demonstration of prediction-label drift, not raw image-feature drift.

## Testing

Automated API tests are implemented using Pytest.

```bash
python -m pytest test_app.py -v
```

## Dataset

RDD2022 — Road Damage Dataset 2022.

Dataset source:
https://figshare.com/articles/dataset/RDD2022_-_The_multi-national_Road_Damage_Dataset_released_through_CRDDC_2022/21431547

## Project Objective

To develop a reproducible road damage classification pipeline that combines deep learning, explainability, model tracking, monitoring and containerised deployment.

## Author

Developed as an end-to-end AI and MLOps project.
