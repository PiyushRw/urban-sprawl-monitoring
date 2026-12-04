from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import evaluate_segmentation, transition_metrics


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
    if predicted.shape != target.shape or predicted.ndim < 2 or len(predicted) < 2:
        raise ValueError("Expected matching mask stacks with at least two time steps.")
    return transition_metrics(predicted[0], predicted[-1], target[0], target[-1])
