from __future__ import annotations

import json
from dataclasses import dataclass
from math import ceil
from pathlib import Path
import re

import numpy as np

from .preprocessing import normalize_image, remap_dynamic_world_label

try:
    import rasterio
    from rasterio.windows import Window
except ImportError:  # pragma: no cover - optional GIS dependency
    rasterio = None
    Window = None


DEFAULT_IMAGE_BANDS = ("B2", "B3", "B4", "B8")
DEFAULT_LABEL_BAND_CANDIDATES = ("dw_label", "label")


@dataclass(frozen=True)
class TileSummary:
    source_files: int
    image_tiles: int
    mask_tiles: int
    train_tiles: int
    val_tiles: int
    tile_size: int
    image_bands: tuple[str, ...]
    label_band: str
    city_tile_counts: dict[str, int]
    validation_cities: tuple[str, ...]


def prepare_gee_export_tiles(
    export_dir: str | Path = "data/raw/gee_exports",
    output_dir: str | Path = "data/processed/tiles",
    tile_size: int = 128,
    val_fraction: float = 0.2,
    image_bands: tuple[str, ...] = DEFAULT_IMAGE_BANDS,
    label_band_candidates: tuple[str, ...] = DEFAULT_LABEL_BAND_CANDIDATES,
    min_labeled_fraction: float = 0.05,
    seed: int = 42,
    clean_output: bool = True,
    max_tiles: int | None = None,
) -> TileSummary:
    """Convert GEE Sentinel-2 + Dynamic World GeoTIFF exports into .npy train/val tiles."""
    if rasterio is None:
        raise ImportError("Install rasterio to prepare GeoTIFF exports.")

    export_paths = sorted(Path(export_dir).glob("*.tif")) + sorted(Path(export_dir).glob("*.tiff"))
    if not export_paths:
        raise FileNotFoundError(
            f"No .tif or .tiff files found in {export_dir}. "
            "Download Google Earth Engine exports into this folder first."
        )

    city_keys = sorted({_city_key(path) for path in export_paths})
    if len(city_keys) < 2 or not 0 < val_fraction < 1:
        raise ValueError("Spatial holdout requires at least two cities and a validation fraction between 0 and 1.")
    output_path = Path(output_dir)
    image_tile_dir = output_path / "images_all"
    mask_tile_dir = output_path / "masks_all"
    train_image_dir = output_path / "train" / "images"
    train_mask_dir = output_path / "train" / "masks"
    val_image_dir = output_path / "val" / "images"
    val_mask_dir = output_path / "val" / "masks"
    for directory in (image_tile_dir, mask_tile_dir, train_image_dir, train_mask_dir, val_image_dir, val_mask_dir):
        directory.mkdir(parents=True, exist_ok=True)
        old_tiles = list(directory.glob("*.npy"))
        if old_tiles and not clean_output:
            raise ValueError("Appending to an existing tile split could leak validation cities; use a fresh output directory.")
        for old_tile in old_tiles:
            old_tile.unlink()

    per_city_limit = ceil(max_tiles / len(city_keys)) if max_tiles is not None and city_keys else None
    city_tile_counts = {city_key: 0 for city_key in city_keys}
    tile_cities = {}
    tile_index = 0
    resolved_label_band = ""
    for export_path in export_paths:
        if max_tiles is not None and tile_index >= max_tiles:
            break
        city_key = _city_key(export_path)
        if per_city_limit is not None and city_tile_counts[city_key] >= per_city_limit:
            continue
        with rasterio.open(export_path) as dataset:
            descriptions = tuple(description or f"band_{index + 1}" for index, description in enumerate(dataset.descriptions))
            image_indexes = _resolve_band_indexes(descriptions, image_bands)
            label_index, resolved_label_band = _resolve_first_band_index(descriptions, label_band_candidates)
            stem = export_path.stem.lower().replace(" ", "_")
            for row in range(0, dataset.height - tile_size + 1, tile_size):
                if max_tiles is not None and tile_index >= max_tiles:
                    break
                if per_city_limit is not None and city_tile_counts[city_key] >= per_city_limit:
                    break
                for col in range(0, dataset.width - tile_size + 1, tile_size):
                    if max_tiles is not None and tile_index >= max_tiles:
                        break
                    if per_city_limit is not None and city_tile_counts[city_key] >= per_city_limit:
                        break
                    window = Window(col, row, tile_size, tile_size)
                    image_tile = np.moveaxis(dataset.read(image_indexes, window=window).astype("float32"), 0, -1)
                    label_tile = dataset.read(label_index, window=window).astype("uint8")
                    image_tile = normalize_image(image_tile)
                    mask_tile = remap_dynamic_world_label(label_tile)
                    if np.count_nonzero(mask_tile) / mask_tile.size < min_labeled_fraction:
                        continue
                    tile_name = f"{stem}_{tile_index:06d}.npy"
                    tile_cities[tile_name] = city_key
                    np.save(image_tile_dir / tile_name, image_tile)
                    np.save(mask_tile_dir / tile_name, mask_tile)
                    tile_index += 1
                    city_tile_counts[city_key] += 1

    image_tiles = sorted(image_tile_dir.glob("*.npy"))
    rng = np.random.default_rng(seed)
    usable_cities = [city for city in city_keys if city_tile_counts[city]]
    if len(usable_cities) < 2:
        raise ValueError("At least two cities must contain usable labeled tiles for spatial holdout.")
    val_count = min(len(usable_cities) - 1, max(1, round(len(usable_cities) * val_fraction)))
    validation_cities = tuple(sorted(rng.permutation(usable_cities)[:val_count].tolist()))

    for image_path in image_tiles:
        mask_path = mask_tile_dir / image_path.name
        if tile_cities[image_path.name] in validation_cities:
            image_target = val_image_dir / image_path.name
            mask_target = val_mask_dir / mask_path.name
        else:
            image_target = train_image_dir / image_path.name
            mask_target = train_mask_dir / mask_path.name
        _copy_array(image_path, image_target)
        _copy_array(mask_path, mask_target)

    summary = TileSummary(
        source_files=len(export_paths),
        image_tiles=len(image_tiles),
        mask_tiles=len(sorted(mask_tile_dir.glob("*.npy"))),
        train_tiles=len(sorted(train_image_dir.glob("*.npy"))),
        val_tiles=len(sorted(val_image_dir.glob("*.npy"))),
        tile_size=tile_size,
        image_bands=image_bands,
        label_band=resolved_label_band,
        city_tile_counts=city_tile_counts,
        validation_cities=validation_cities,
    )
    (output_path / "tile_summary.json").write_text(json.dumps(summary.__dict__, indent=2), encoding="utf-8")
    return summary


def _copy_array(source: Path, target: Path) -> None:
    target.write_bytes(source.read_bytes())


def _city_key(path: Path) -> str:
    stem = path.stem.lower()
    match = re.match(r"(.+?)_sentinel2_", stem)
    if match:
        return match.group(1)
    return stem.split("_")[0]


def _resolve_band_indexes(descriptions: tuple[str, ...], requested_bands: tuple[str, ...]) -> list[int]:
    indexes = []
    lowered = [description.lower() for description in descriptions]
    for band_name in requested_bands:
        normalized = band_name.lower()
        matches = [index for index, description in enumerate(lowered) if description == normalized or description.endswith(f"_{normalized}")]
        if not matches:
            raise ValueError(f"Band '{band_name}' not found. Available bands: {descriptions}")
        indexes.append(matches[0] + 1)
    return indexes


def _resolve_first_band_index(descriptions: tuple[str, ...], candidates: tuple[str, ...]) -> tuple[int, str]:
    lowered = [description.lower() for description in descriptions]
    for candidate in candidates:
        normalized = candidate.lower()
        matches = [index for index, description in enumerate(lowered) if description == normalized or description.endswith(f"_{normalized}")]
        if matches:
            return matches[0] + 1, descriptions[matches[0]]
    raise ValueError(f"None of label bands {candidates} found. Available bands: {descriptions}")
