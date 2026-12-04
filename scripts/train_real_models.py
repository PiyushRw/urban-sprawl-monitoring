from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.urban_sprawl.training import SegmentationTileDataset, TrainingConfig, compare_models


def city_counts(image_dir: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    for path in image_dir.glob("*.npy"):
        match = re.match(r"(.+?)_sentinel2_", path.name.lower())
        city = match.group(1).replace("_", " ").title() if match else "Unknown"
        counts[city] = counts.get(city, 0) + 1
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Attention U-Net and DeepLabV3+ Lite on prepared real satellite tiles.")
    parser.add_argument("--tiles-dir", default="data/processed/tiles", help="Prepared tile root from prepare_gee_tiles.py.")
    parser.add_argument("--models-dir", default="models", help="Where checkpoints and metric summaries are saved.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--label-offset", type=int, choices=(0, 1), default=1, help="Subtract this from project mask labels during training.")
    parser.add_argument("--ignore-index", type=int, default=-100, help="Internal value used for no-data/background pixels.")
    args = parser.parse_args()

    tiles = Path(args.tiles_dir)
    train_dataset = SegmentationTileDataset(
        tiles / "train" / "images",
        tiles / "train" / "masks",
        augment=True,
        label_offset=args.label_offset,
        ignore_index=args.ignore_index,
    )
    val_dataset = SegmentationTileDataset(
        tiles / "val" / "images",
        tiles / "val" / "masks",
        augment=False,
        label_offset=args.label_offset,
        ignore_index=args.ignore_index,
    )
    train_cities = city_counts(tiles / "train" / "images")
    val_cities = city_counts(tiles / "val" / "images")
    if not train_cities or not val_cities or train_cities.keys() & val_cities.keys():
        parser.error("Train and validation cities must be nonempty and disjoint; regenerate tiles.")
    print("Training tile distribution:")
    print(json.dumps(
        {
            "train": train_cities,
            "val": val_cities,
        },
        indent=2,
    ))
    model_options = dict(num_classes=5 - args.label_offset, label_offset=args.label_offset)
    configs = [
        TrainingConfig(
            "attention_unet",
            **model_options,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            ignore_index=args.ignore_index,
        ),
        TrainingConfig(
            "deeplabv3_plus",
            **model_options,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            ignore_index=args.ignore_index,
        ),
    ]
    results = compare_models(train_dataset, val_dataset, configs, model_dir=args.models_dir)
    output_path = Path(args.models_dir) / "model_comparison_metrics.json"
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("Training complete.")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
