import numpy as np

try:
    import rasterio
except ImportError:  # pragma: no cover - optional GIS dependency
    rasterio = None


def normalize_image(image: np.ndarray) -> np.ndarray:
    """Normalize a satellite image band-wise to the range 0..1."""
    image = np.nan_to_num(image.astype("float32"), nan=0.0, posinf=0.0, neginf=0.0)
    mins = image.min(axis=(0, 1), keepdims=True)
    maxs = image.max(axis=(0, 1), keepdims=True)
    normalized = (image - mins) / np.maximum(maxs - mins, 1e-6)
    return np.nan_to_num(normalized, nan=0.0, posinf=1.0, neginf=0.0).clip(0, 1)


def normalize_stack(stack: np.ndarray) -> np.ndarray:
    """Normalize every time step in a temporal image stack."""
    return np.stack([normalize_image(image) for image in stack])


def tile_image(image: np.ndarray, tile_size: int = 64) -> list[np.ndarray]:
    """Split an image into non-overlapping square tiles."""
    height, width = image.shape[:2]
    tiles = []
    for row in range(0, height - tile_size + 1, tile_size):
        for col in range(0, width - tile_size + 1, tile_size):
            tiles.append(image[row : row + tile_size, col : col + tile_size])
    return tiles


def read_geotiff(path: str, band_indexes: tuple[int, ...] = (1, 2, 3, 4)) -> tuple[np.ndarray, dict]:
    """Read selected GeoTIFF bands as a height-width-channel array."""
    if rasterio is None:
        raise ImportError("Install rasterio to read GeoTIFF imagery.")
    with rasterio.open(path) as dataset:
        bands = dataset.read(band_indexes).astype("float32")
        profile = dataset.profile.copy()
    return np.moveaxis(bands, 0, -1), profile


def write_geotiff(path: str, array: np.ndarray, reference_profile: dict) -> None:
    """Write a single-band GIS-compatible GeoTIFF using a source profile."""
    if rasterio is None:
        raise ImportError("Install rasterio to write GeoTIFF outputs.")
    profile = reference_profile.copy()
    profile.update(count=1, dtype=str(array.dtype), compress="lzw")
    with rasterio.open(path, "w", **profile) as dataset:
        dataset.write(array, 1)


def remap_dynamic_world_label(label: np.ndarray) -> np.ndarray:
    """Map Dynamic World labels to project classes: urban, vegetation, water, barren."""
    output = np.zeros(label.shape, dtype=np.uint8)
    output[np.isin(label, [1, 2, 3, 4, 5])] = 2
    output[label == 0] = 3
    output[label == 6] = 1
    output[label == 7] = 4
    return output
