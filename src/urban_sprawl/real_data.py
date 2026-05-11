from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np

from .data_catalog import get_city
from .preprocessing import normalize_image, remap_dynamic_world_label

try:
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.windows import Window
except ImportError:  # pragma: no cover - optional GIS dependency
    rasterio = None
    Resampling = None
    Window = None


REAL_DATA_CITY_PREFIXES = {
    "pune_sentinel2": "Pune",
    "surat_sentinel2": "Surat",
}


@dataclass(frozen=True)
class RealCityStack:
    image_stack: np.ndarray
    segmentation_stack: np.ndarray
    built_probability_stack: np.ndarray
    bounds: tuple[float, float, float, float]
    years: tuple[int, ...]


def available_real_data_cities(export_dir: str | Path = "data/raw/gee_exports") -> set[str]:
    export_path = Path(export_dir)
    if not export_path.exists():
        return set()

    names = set()
    for tif_path in export_path.glob("*.tif"):
        stem = tif_path.stem.lower()
        for prefix, city_name in REAL_DATA_CITY_PREFIXES.items():
            if stem.startswith(prefix):
                names.add(city_name)
    return names


def load_real_city_stack(
    city_name: str,
    export_dir: str | Path = "data/raw/gee_exports",
    size: int = 256,
    years: tuple[int, ...] = (2016, 2019, 2022, 2025),
) -> RealCityStack | None:
    """Load a downsampled real Sentinel-2/Dynamic World mosaic for dashboard analysis."""
    if rasterio is None:
        return None

    city_prefix = _city_prefix(city_name)
    if city_prefix is None:
        return None

    paths = sorted(Path(export_dir).glob(f"{city_prefix}*.tif"))
    if not paths:
        return None

    city = get_city(city_name)
    source_path = _path_covering_city_center(paths, city.center_lon, city.center_lat)

    image_stacks = []
    label_stacks = []
    probability_stacks = []

    with rasterio.open(source_path) as dataset:
        band_descriptions = tuple(dataset.descriptions)
        center_row, center_col = dataset.index(city.center_lon, city.center_lat)
        crop_size = min(768, dataset.width, dataset.height)
        col_off = int(np.clip(center_col - crop_size // 2, 0, max(0, dataset.width - crop_size)))
        row_off = int(np.clip(center_row - crop_size // 2, 0, max(0, dataset.height - crop_size)))
        window = Window(col_off, row_off, crop_size, crop_size)
        left, bottom, right, top = rasterio.windows.bounds(window, dataset.transform)
        bounds = (left, bottom, right, top)

        for year in years:
            image_indexes = _band_indexes(band_descriptions, (f"{year}_B4", f"{year}_B3", f"{year}_B2", f"{year}_B8"))
            label_index = _band_indexes(band_descriptions, (f"{year}_dw_label",))[0]
            probability_index = _band_indexes(band_descriptions, (f"{year}_dw_built_probability",))[0]

            image = _read_window(dataset, image_indexes, window, size, Resampling.bilinear)
            label = _read_window(dataset, (label_index,), window, size, Resampling.nearest)[..., 0]
            built_probability = _read_window(dataset, (probability_index,), window, size, Resampling.bilinear)[..., 0]

            image_stacks.append(normalize_image(image))
            label_stacks.append(remap_dynamic_world_label(label.astype(np.uint8)))
            probability_stacks.append(np.nan_to_num(built_probability.astype("float32"), nan=0.0).clip(0, 1))

    return RealCityStack(
        image_stack=np.stack(image_stacks),
        segmentation_stack=np.stack(label_stacks),
        built_probability_stack=np.stack(probability_stacks),
        bounds=bounds,
        years=years,
    )


def _city_prefix(city_name: str) -> str | None:
    normalized = city_name.casefold()
    for prefix, name in REAL_DATA_CITY_PREFIXES.items():
        if name.casefold() == normalized:
            return prefix
    return None


def _path_covering_city_center(paths: list[Path], lon: float, lat: float) -> Path:
    fallback = paths[0]
    for path in paths:
        with rasterio.open(path) as dataset:
            left, bottom, right, top = dataset.bounds
            if left <= lon <= right and bottom <= lat <= top:
                return path
    return fallback


def _read_window(dataset, indexes: tuple[int, ...], window, size: int, resampling) -> np.ndarray:
    data = dataset.read(
        indexes,
        window=window,
        out_shape=(len(indexes), size, size),
        resampling=resampling,
    )
    return np.moveaxis(data.astype("float32"), 0, -1)


def _combined_bounds(paths: list[Path]) -> tuple[float, float, float, float]:
    lefts = []
    bottoms = []
    rights = []
    tops = []
    for path in paths:
        with rasterio.open(path) as dataset:
            left, bottom, right, top = dataset.bounds
            lefts.append(left)
            bottoms.append(bottom)
            rights.append(right)
            tops.append(top)
    return min(lefts), min(bottoms), max(rights), max(tops)


def _read_mosaic(
    paths: list[Path],
    indexes: tuple[int, ...],
    bounds: tuple[float, float, float, float],
    size: int,
    resampling,
) -> np.ndarray:
    left, bottom, right, top = bounds
    width = size
    height = max(1, round(size * (top - bottom) / max(right - left, 1e-9)))
    output = np.zeros((height, width, len(indexes)), dtype="float32")

    for path in paths:
        with rasterio.open(path) as dataset:
            tile_left, tile_bottom, tile_right, tile_top = dataset.bounds
            col_start = int(round((tile_left - left) / (right - left) * width))
            col_end = int(round((tile_right - left) / (right - left) * width))
            row_start = int(round((top - tile_top) / (top - bottom) * height))
            row_end = int(round((top - tile_bottom) / (top - bottom) * height))
            tile_width = max(1, col_end - col_start)
            tile_height = max(1, row_end - row_start)
            data = dataset.read(
                indexes,
                out_shape=(len(indexes), tile_height, tile_width),
                resampling=resampling,
            )
            output[row_start:row_end, col_start:col_end] = np.moveaxis(data.astype("float32"), 0, -1)

    return output


def _band_indexes(descriptions: tuple[str | None, ...], names: tuple[str, ...]) -> tuple[int, ...]:
    lowered = [(description or "").lower() for description in descriptions]
    indexes = []
    for name in names:
        normalized = name.lower()
        try:
            indexes.append(lowered.index(normalized) + 1)
        except ValueError as exc:
            available = ", ".join(description or f"band_{index + 1}" for index, description in enumerate(descriptions))
            raise ValueError(f"Band '{name}' not found. Available bands: {available}") from exc
    return tuple(indexes)


def city_slug_from_export(path: Path) -> str:
    match = re.match(r"(.+?)_sentinel2_", path.stem.lower())
    return match.group(1) if match else path.stem.lower()
