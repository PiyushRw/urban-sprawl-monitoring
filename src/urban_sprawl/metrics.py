import numpy as np


def iou_score(prediction: np.ndarray, target: np.ndarray, class_id: int) -> float:
    pred = prediction == class_id
    truth = target == class_id
    intersection = np.logical_and(pred, truth).sum()
    union = np.logical_or(pred, truth).sum()
    return float(intersection / union) if union else 1.0


def dice_score(prediction: np.ndarray, target: np.ndarray, class_id: int) -> float:
    pred = prediction == class_id
    truth = target == class_id
    overlap = np.logical_and(pred, truth).sum()
    total = pred.sum() + truth.sum()
    return float((2 * overlap) / total) if total else 1.0


def pixel_accuracy(prediction: np.ndarray, target: np.ndarray) -> float:
    return float((prediction == target).mean())


def precision_recall_f1(prediction: np.ndarray, target: np.ndarray, class_id: int) -> dict[str, float]:
    pred = prediction == class_id
    truth = target == class_id
    true_positive = np.logical_and(pred, truth).sum()
    false_positive = np.logical_and(pred, ~truth).sum()
    false_negative = np.logical_and(~pred, truth).sum()

    precision = true_positive / max(true_positive + false_positive, 1)
    recall = true_positive / max(true_positive + false_negative, 1)
    f1 = (2 * precision * recall) / max(precision + recall, 1e-12)
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def evaluate_segmentation(prediction: np.ndarray, target: np.ndarray, num_classes: int = 5) -> dict[str, float]:
    present_classes = [class_id for class_id in range(num_classes) if np.any(target == class_id)]
    scored_classes = present_classes or list(range(num_classes))
    per_class_iou = [iou_score(prediction, target, class_id) for class_id in scored_classes]
    per_class_dice = [dice_score(prediction, target, class_id) for class_id in scored_classes]
    urban_prf = precision_recall_f1(prediction, target, class_id=1)
    return {
        "mean_iou": round(float(np.mean(per_class_iou)), 4),
        "mean_dice": round(float(np.mean(per_class_dice)), 4),
        "pixel_accuracy": round(pixel_accuracy(prediction, target), 4),
        "urban_precision": round(urban_prf["precision"], 4),
        "urban_recall": round(urban_prf["recall"], 4),
        "urban_f1": round(urban_prf["f1"], 4),
    }


def change_detection_accuracy(
    predicted_initial: np.ndarray,
    predicted_final: np.ndarray,
    target_initial: np.ndarray,
    target_final: np.ndarray,
) -> float:
    predicted_change = np.logical_and(~predicted_initial.astype(bool), predicted_final.astype(bool))
    target_change = np.logical_and(~target_initial.astype(bool), target_final.astype(bool))
    return float((predicted_change == target_change).mean())
