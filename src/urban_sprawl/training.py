from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import time

import numpy as np

from .metrics import evaluate_segmentation
from .models import build_model

try:
    import torch
    from torch.utils.data import DataLoader, Dataset
except ImportError:  # pragma: no cover - optional training dependency
    torch = None
    DataLoader = None
    Dataset = object


@dataclass
class TrainingConfig:
    architecture: str
    epochs: int = 20
    batch_size: int = 8
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    num_classes: int = 4
    in_channels: int = 4
    label_offset: int = 1
    eval_num_classes: int = 5
    ignore_index: int = -100


class SegmentationTileDataset(Dataset):
    """Loads image and mask tiles saved as .npy arrays."""

    def __init__(
        self,
        image_dir: str | Path,
        mask_dir: str | Path,
        augment: bool = True,
        label_offset: int = 1,
        ignore_index: int = -100,
    ):
        if torch is None:
            raise ImportError("Install torch to use SegmentationTileDataset.")
        self.image_paths = sorted(Path(image_dir).glob("*.npy"))
        self.mask_paths = sorted(Path(mask_dir).glob("*.npy"))
        if len(self.image_paths) != len(self.mask_paths):
            raise ValueError("Image and mask tile counts do not match.")
        self.augment = augment
        self.label_offset = label_offset
        self.ignore_index = ignore_index

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int):
        image = np.nan_to_num(np.load(self.image_paths[index]).astype("float32"), nan=0.0, posinf=1.0, neginf=0.0)
        image = np.clip(image, 0, 1)
        mask = np.load(self.mask_paths[index]).astype("int64")
        if self.label_offset:
            valid = mask >= self.label_offset
            mask = np.where(valid, mask - self.label_offset, self.ignore_index)
        if self.augment:
            image, mask = random_spatial_augment(image, mask)
        image_tensor = torch.from_numpy(image.transpose(2, 0, 1))
        mask_tensor = torch.from_numpy(mask)
        return image_tensor, mask_tensor


def random_spatial_augment(image: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if np.random.random() < 0.5:
        image = np.flip(image, axis=1)
        mask = np.flip(mask, axis=1)
    if np.random.random() < 0.5:
        image = np.flip(image, axis=0)
        mask = np.flip(mask, axis=0)
    rotations = int(np.random.randint(0, 4))
    image = np.rot90(image, rotations, axes=(0, 1))
    mask = np.rot90(mask, rotations, axes=(0, 1))
    jitter = np.random.uniform(0.92, 1.08)
    image = np.clip(image * jitter, 0, 1)
    return np.ascontiguousarray(image), np.ascontiguousarray(mask)


def train_one_model(train_dataset, val_dataset, config: TrainingConfig, output_path: str | Path) -> dict[str, float]:
    if torch is None:
        raise ImportError("Install torch to train models.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(config.architecture, config.in_channels, config.num_classes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    class_weights = estimate_class_weights(train_dataset, config.num_classes).to(device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights, ignore_index=config.ignore_index)
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    history_path = output_path.with_suffix(".history.jsonl")
    history_path.write_text("", encoding="utf-8")
    print(
        f"\nTraining {config.architecture} on {device} "
        f"({len(train_dataset)} train tiles, {len(val_dataset)} val tiles, {config.epochs} epochs)",
        flush=True,
    )
    print(f"Class weights: {[round(float(value), 4) for value in class_weights.detach().cpu()]}", flush=True)

    best_miou = -1.0
    best_metrics: dict[str, float] = {}
    for epoch in range(1, config.epochs + 1):
        started = time.perf_counter()
        model.train()
        total_loss = 0.0
        batches = 0
        skipped_batches = 0
        for images, masks in train_loader:
            images = images.to(device)
            masks = masks.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = loss_fn(logits, masks)
            if not torch.isfinite(loss):
                skipped_batches += 1
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += float(loss.detach().cpu())
            batches += 1

        metrics = evaluate_torch_model(
            model,
            val_loader,
            train_num_classes=config.num_classes,
            eval_num_classes=config.eval_num_classes,
            label_offset=config.label_offset,
            ignore_index=config.ignore_index,
            device=device,
        )
        train_loss = total_loss / max(batches, 1)
        metrics["epoch"] = epoch
        metrics["train_loss"] = round(train_loss, 6)
        metrics["skipped_batches"] = skipped_batches
        metrics["elapsed_seconds"] = round(time.perf_counter() - started, 2)
        with history_path.open("a", encoding="utf-8") as history_file:
            history_file.write(json.dumps(metrics) + "\n")
        print(
            f"[{config.architecture}] epoch {epoch}/{config.epochs} "
            f"loss={train_loss:.4f} miou={metrics['mean_iou']:.4f} "
            f"acc={metrics['pixel_accuracy']:.4f} urban_f1={metrics['urban_f1']:.4f} "
            f"skipped={skipped_batches}",
            flush=True,
        )
        if metrics["mean_iou"] > best_miou:
            best_miou = metrics["mean_iou"]
            best_metrics = metrics
            torch.save(
                {
                    "architecture": config.architecture,
                    "state_dict": model.state_dict(),
                    "metrics": metrics,
                    "class_weights": class_weights.detach().cpu().tolist(),
                    "label_offset": config.label_offset,
                    "num_classes": config.num_classes,
                    "in_channels": config.in_channels,
                },
                output_path,
            )
            print(f"[{config.architecture}] saved new best checkpoint: {output_path}", flush=True)
    return best_metrics


def evaluate_torch_model(
    model,
    loader,
    train_num_classes: int,
    eval_num_classes: int,
    label_offset: int,
    ignore_index: int,
    device,
) -> dict[str, float]:
    predictions = []
    targets = []
    model.eval()
    with torch.no_grad():
        for images, masks in loader:
            logits = model(images.to(device))
            predictions.append(logits.argmax(dim=1).cpu().numpy())
            targets.append(masks.numpy())
    train_prediction = np.concatenate(predictions)
    train_target = np.concatenate(targets)
    valid = train_target != ignore_index
    train_prediction = train_prediction[valid]
    train_target = train_target[valid]
    prediction = train_prediction + label_offset
    target = train_target + label_offset
    metrics = evaluate_segmentation(prediction, target, num_classes=eval_num_classes)
    metrics["predicted_classes"] = _class_histogram(prediction, eval_num_classes)
    metrics["target_classes"] = _class_histogram(target, eval_num_classes)
    metrics["train_predicted_classes"] = _class_histogram(train_prediction, train_num_classes)
    metrics["train_target_classes"] = _class_histogram(train_target, train_num_classes)
    return metrics


def estimate_class_weights(dataset, num_classes: int) -> "torch.Tensor":
    """Estimate inverse-frequency class weights from mask tiles.

    Dynamic World exports for this project usually contain classes 1..4 only.
    If class 0 is absent, giving it normal weight encourages an unhelpful
    all-background cold start, so absent classes receive zero loss weight.
    """
    counts = np.zeros(num_classes, dtype=np.float64)
    label_offset = getattr(dataset, "label_offset", 0)
    ignore_index = getattr(dataset, "ignore_index", -100)
    for mask_path in dataset.mask_paths:
        mask = np.load(mask_path).astype("int64")
        if label_offset:
            valid = mask >= label_offset
            mask = np.where(valid, mask - label_offset, ignore_index)
        values, frequencies = np.unique(mask, return_counts=True)
        for value, frequency in zip(values, frequencies):
            class_id = int(value)
            if 0 <= class_id < num_classes:
                counts[class_id] += int(frequency)

    present = counts > 0
    weights = np.zeros(num_classes, dtype=np.float32)
    if present.any():
        median_count = np.median(counts[present])
        weights[present] = median_count / np.maximum(counts[present], 1)
        weights = np.clip(weights, 0.05, 10.0)
        weights[~present] = 0.0
    return torch.tensor(weights, dtype=torch.float32)


def _class_histogram(array: np.ndarray, num_classes: int) -> dict[str, int]:
    values, counts = np.unique(array, return_counts=True)
    histogram = {str(class_id): 0 for class_id in range(num_classes)}
    for value, count in zip(values, counts):
        class_id = int(value)
        if 0 <= class_id < num_classes:
            histogram[str(class_id)] = int(count)
    return histogram


def compare_models(train_dataset, val_dataset, configs: list[TrainingConfig], model_dir: str | Path = "models") -> dict[str, dict[str, float]]:
    results = {}
    for config in configs:
        output_path = Path(model_dir) / f"{config.architecture}.pt"
        print(f"\nStarting model: {config.architecture}", flush=True)
        results[config.architecture] = train_one_model(train_dataset, val_dataset, config, output_path)
    return results
