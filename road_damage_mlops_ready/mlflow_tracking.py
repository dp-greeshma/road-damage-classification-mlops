from pathlib import Path
import json
import zipfile
import mlflow

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
ZIP_PATH = ARTIFACTS_DIR / "road_damage_model_artifacts.zip"
EXTRACT_DIR = ARTIFACTS_DIR / "extracted"
MLRUNS_DIR = BASE_DIR / "mlruns"

def main():
    if not ZIP_PATH.is_file():
        raise FileNotFoundError(
            f"Missing backup ZIP: {ZIP_PATH}\n"
            "Keep road_damage_model_artifacts.zip inside the artifacts folder."
        )

    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(ZIP_PATH, "r") as archive:
        # Reject unexpected paths before extracting.
        for member in archive.infolist():
            destination = (EXTRACT_DIR / member.filename).resolve()
            if not destination.is_relative_to(EXTRACT_DIR.resolve()):
                raise ValueError(f"Unsafe ZIP path: {member.filename}")
        archive.extractall(EXTRACT_DIR)

    model_dir = EXTRACT_DIR / "models"
    if not model_dir.is_dir():
        raise FileNotFoundError(
            f"Expected models folder was not found at: {model_dir}"
        )

    print("MODEL BACKUP EXTRACTED SUCCESSFULLY")
    print("Model directory:", model_dir)

    MLRUNS_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"file:{MLRUNS_DIR.resolve().as_posix()}")
    mlflow.set_experiment("Road_Damage_Classification")

    # These are the previously measured project results.
    metrics = {
        "efficientnet_test_accuracy": 0.8972,
        "efficientnet_macro_precision": 0.8712,
        "efficientnet_macro_recall": 0.8611,
        "efficientnet_macro_f1": 0.8651,
        "hog_test_accuracy": 0.6731,
        "hog_macro_f1": 0.5466,
        "onnx_prediction_agreement": 1.0,
        "onnx_cpu_speedup": 3.16
    }

    params = {
        "dataset": "RDD2022 India",
        "num_classes": 4,
        "image_size": 224,
        "deep_learning_model": "EfficientNet-B0",
        "baseline_model": "HOG + SVM",
        "optimizer": "AdamW",
        "learning_rate": 0.0001,
        "training_epochs": 15,
        "batch_size": 32,
        "training_hardware": "Tesla T4 GPU",
        "inference_format": "ONNX"
    }

    metrics_file = ARTIFACTS_DIR / "metrics_summary.json"
    metrics_file.write_text(json.dumps(metrics, indent=4), encoding="utf-8")

    with mlflow.start_run(run_name="EfficientNet_vs_HOG") as run:
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.set_tag("project", "AI Road Damage Classification")
        mlflow.set_tag("task", "Four-class image classification")

        mlflow.log_artifact(str(metrics_file), artifact_path="reports")

        for file_path in model_dir.rglob("*"):
            if file_path.is_file():
                mlflow.log_artifact(
                    str(file_path),
                    artifact_path="model_artifacts"
                )

        run_id = run.info.run_id

    print("\nMLFLOW EXPERIMENT LOGGED SUCCESSFULLY")
    print("Run ID:", run_id)
    print("Tracking store:", MLRUNS_DIR)
    print("\nSTAGE 11.1 COMPLETED")

if __name__ == "__main__":
    main()
