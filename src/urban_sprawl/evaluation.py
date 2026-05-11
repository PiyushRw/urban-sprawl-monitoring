from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import change_detection_accuracy, evaluate_segmentation


def evaluate_prediction_files(
    prediction_path: str | Path,
    target_path: str | Path,
    output_csv: str | Path = "data/outputs/evaluation_metrics.csv",
) -> dict[str, float]:
    prediction = np.load(prediction_path)
    target = np.load(target_path)
    metrics = evaluate_segmentation(prediction, target)
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([metrics]).to_csv(output_csv, index=False)
    return metrics


def evaluate_change_detection_files(
    predicted_masks_path: str | Path,
    target_masks_path: str | Path,
) -> dict[str, float]:
    predicted = np.load(predicted_masks_path)
    target = np.load(target_masks_path)
    accuracy = change_detection_accuracy(predicted[0], predicted[-1], target[0], target[-1])
    return {"change_detection_accuracy": round(accuracy, 4)}
