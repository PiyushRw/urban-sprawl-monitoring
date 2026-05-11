import numpy as np

from .segmentation import URBAN


def built_up_masks(segmentation_stack: np.ndarray) -> np.ndarray:
    """Return binary built-up masks from class-label segmentation maps."""
    return segmentation_stack == URBAN


def expansion_mask(initial_mask: np.ndarray, final_mask: np.ndarray) -> np.ndarray:
    """Pixels that were not urban initially but are urban in the final date."""
    return np.logical_and(~initial_mask, final_mask)


def growth_metrics(masks: np.ndarray) -> dict[str, float | int]:
    """Compute simple urban expansion indicators."""
    initial = masks[0]
    final = masks[-1]
    newly_urban = expansion_mask(initial, final)

    initial_count = int(initial.sum())
    final_count = int(final.sum())
    new_count = int(newly_urban.sum())
    growth_percent = 0.0 if initial_count == 0 else (new_count / initial_count) * 100

    return {
        "initial_urban_pixels": initial_count,
        "final_urban_pixels": final_count,
        "newly_urban_pixels": new_count,
        "growth_percent": round(growth_percent, 2),
    }


def urban_density_heatmap(mask: np.ndarray, window: int = 9) -> np.ndarray:
    """Approximate local urban density with a moving square window."""
    pad = window // 2
    padded = np.pad(mask.astype(float), pad, mode="edge")
    out = np.zeros(mask.shape, dtype=float)
    for row in range(mask.shape[0]):
        for col in range(mask.shape[1]):
            out[row, col] = padded[row : row + window, col : col + window].mean()
    return out

