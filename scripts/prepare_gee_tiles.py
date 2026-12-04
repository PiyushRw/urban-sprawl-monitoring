from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.urban_sprawl.gee_tiles import prepare_gee_export_tiles


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare training tiles from Google Earth Engine GeoTIFF exports.")
    parser.add_argument("--export-dir", default="data/raw/gee_exports", help="Folder containing downloaded GEE .tif exports.")
    parser.add_argument("--output-dir", default="data/processed/tiles", help="Folder for generated train/val .npy tiles.")
    parser.add_argument("--tile-size", type=int, default=128, help="Square tile size in pixels.")
    parser.add_argument("--val-fraction", type=float, default=0.2, help="Fraction of usable cities held out for validation.")
    parser.add_argument("--max-tiles", type=int, help="Optional cap for a faster first training run.")
    args = parser.parse_args()

    summary = prepare_gee_export_tiles(
        export_dir=args.export_dir,
        output_dir=args.output_dir,
        tile_size=args.tile_size,
        val_fraction=args.val_fraction,
        max_tiles=args.max_tiles,
    )
    print("Prepared Google Earth Engine tiles.")
    print(summary)


if __name__ == "__main__":
    main()
