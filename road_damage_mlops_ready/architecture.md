
# Road Damage Classification – System Architecture

```mermaid
flowchart TD
    A[Road Damage Images - RDD2022 India] --> B[Image Preprocessing]
    B --> C[Damage Crop Extraction]
    C --> D[Leakage-Safe Dataset Splitting]

    D --> E[HOG + SVM Baseline]
    D --> F[EfficientNet-B0 Training]

    E --> G[Model Evaluation]
    F --> G

    G --> H[Grad-CAM Explainability]
    G --> I[ONNX Model Export]

    I --> J[ONNX Runtime]
    J --> K[FastAPI Application]

    K --> L[Single Image Prediction]
    K --> M[Batch Prediction]
    K --> N[Health and Model Info]

    O[MLflow Tracking and Registry] --> F
    P[Evidently Drift Monitoring] --> K

    K --> Q[Docker Container]
    Q --> R[Docker Compose Deployment]

    S[Pytest] --> T[GitHub Actions CI]
