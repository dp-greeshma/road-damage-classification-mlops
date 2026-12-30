
from pathlib import Path

import numpy as np
import pandas as pd

from evidently import Report
from evidently.presets import DataDriftPreset

BASE_DIR = Path(__file__).resolve().parent

RESULTS_PATH = (
    BASE_DIR / "artifacts" / "extracted" /
    "models" / "efficientnet_test_results.npz"
)

REPORT_DIR = BASE_DIR / "drift_reports"
REPORT_DIR.mkdir(exist_ok=True)


def main():
    if not RESULTS_PATH.is_file():
        raise FileNotFoundError(RESULTS_PATH)

    data = np.load(RESULTS_PATH)

    y_true = data["y_true"]
    class_names = data["class_names"].astype(str)

    # Reference: actual held-out test class distribution
    reference_data = pd.DataFrame({
        "class_label": class_names[y_true]
    })

    # Simulate a shifted production class distribution
    rng = np.random.default_rng(42)

    shifted_probs = [0.65, 0.15, 0.15, 0.05]

    current_labels = rng.choice(
        class_names,
        size=len(reference_data),
        p=shifted_probs
    )

    current_data = pd.DataFrame({
        "class_label": current_labels
    })

    print("\nREFERENCE DISTRIBUTION")
    print(reference_data["class_label"].value_counts(normalize=True))

    print("\nSIMULATED PRODUCTION DISTRIBUTION")
    print(current_data["class_label"].value_counts(normalize=True))

    reference_data.to_csv(
        REPORT_DIR / "reference_data.csv", index=False
    )

    current_data.to_csv(
        REPORT_DIR / "simulated_production_data.csv", index=False
    )

    report = Report([
        DataDriftPreset()
    ])

    snapshot = report.run(
        current_data=current_data,
        reference_data=reference_data
    )

    report_path = REPORT_DIR / "data_drift_report.html"
    snapshot.save_html(str(report_path))

    print("\nDRIFT MONITORING COMPLETED")
    print("HTML report:", report_path.resolve())


if __name__ == "__main__":
    main()
