from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.urban_sprawl.sentinel2_dataset import SentinelDatasetSpec, city_lookup, write_dataset_files


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a Sentinel-2 urban sprawl dataset manifest and Google Earth Engine export scripts."
    )
    parser.add_argument("--output-dir", default="data/sentinel2_dataset", help="Where to write the dataset catalog.")
    parser.add_argument("--years", nargs="+", type=int, default=[2016, 2019, 2022, 2025], help="Composite years.")
    parser.add_argument("--cities", nargs="*", help="Optional city names. Defaults to all major Indian cities.")
    parser.add_argument("--cloud-percent", type=int, default=25, help="Maximum Sentinel-2 cloudy pixel percentage.")
    parser.add_argument("--start-month", type=int, default=1, help="Composite start month.")
    parser.add_argument("--end-month", type=int, default=12, help="Composite end month.")
    parser.add_argument("--scale-m", type=int, default=10, help="Export scale in meters.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    spec = SentinelDatasetSpec(
        years=tuple(args.years),
        cloud_percent=args.cloud_percent,
        start_month=args.start_month,
        end_month=args.end_month,
        scale_m=args.scale_m,
    )
    summary = write_dataset_files(
        output_dir=args.output_dir,
        cities=city_lookup(args.cities),
        spec=spec,
    )
    print("Created Sentinel-2 urban sprawl dataset catalog.")
    for key, value in summary.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
