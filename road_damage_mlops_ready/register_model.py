
from pathlib import Path

import mlflow
import mlflow.onnx
import onnx
from mlflow.tracking import MlflowClient

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "artifacts" / "extracted" / "models" / "efficientnet_b0.onnx"

# Use a separate SQLite database for Model Registry.
# The existing mlruns folder and experiment remain untouched.
DB_PATH = BASE_DIR / "mlflow_registry.db"
TRACKING_URI = f"sqlite:///{DB_PATH.as_posix()}"

MODEL_NAME = "RoadDamageEfficientNetB0"


def main():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"ONNX model not found: {MODEL_PATH}")

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_registry_uri(TRACKING_URI)
    mlflow.set_experiment("Road_Damage_Model_Registry")

    onnx_model = onnx.load(str(MODEL_PATH))
    onnx.checker.check_model(onnx_model)

    with mlflow.start_run(run_name="EfficientNetB0_Registry") as run:
        model_info = mlflow.onnx.log_model(
            onnx_model=onnx_model,
            name="efficientnet_b0",
            registered_model_name=MODEL_NAME,
            metadata={
                "dataset": "RDD2022 India",
                "architecture": "EfficientNet-B0",
                "input_size": "224x224",
                "classes": "4",
                "test_accuracy": "0.8972",
                "test_macro_f1": "0.8651"
            }
        )

        print("RUN ID:", run.info.run_id)
        print("MODEL URI:", model_info.model_uri)

    client = MlflowClient()
    versions = client.search_model_versions(
        f"name='{MODEL_NAME}'"
    )

    print("\nREGISTERED MODEL:", MODEL_NAME)

    for version in versions:
        print("MODEL VERSION:", version.version)
        print("STATUS:", version.status)
        print("RUN ID:", version.run_id)

    print("\nMODEL REGISTRY REGISTRATION COMPLETED")


if __name__ == "__main__":
    main()
