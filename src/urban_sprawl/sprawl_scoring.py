from __future__ import annotations

import numpy as np

from .change_detection import expansion_mask, urban_density_heatmap


def edge_expansion_score(previous_mask: np.ndarray, current_mask: np.ndarray) -> np.ndarray:
    """Score new built-up pixels by how strongly they expand the urban edge."""
    new_growth = expansion_mask(previous_mask, current_mask).astype(float)
    edge_pressure = urban_density_heatmap(previous_mask, window=11)
    return np.clip(new_growth * (0.35 + edge_pressure), 0, 1)


def sprawl_severity_score(
    masks: np.ndarray,
    population_pressure: np.ndarray | None = None,
    heat_island_proxy: np.ndarray | None = None,
) -> dict[str, float]:
    """Combine growth, fragmentation, density, and proxy pressure into a 0-100 score."""
    if masks.shape[0] < 2:
        return {"severity_score": 0.0, "growth_pressure": 0.0, "fragmentation_proxy": 0.0}

    previous = masks[-2]
    current = masks[-1]
    new_growth = expansion_mask(previous, current)
    current_count = max(int(current.sum()), 1)
    growth_pressure = float(new_growth.sum() / current_count)
    density = urban_density_heatmap(current, window=13)
    fragmentation_proxy = float(((density > 0.05) & (density < 0.45) & current).mean())

    population_component = float(np.nanmean(population_pressure)) if population_pressure is not None else 0.35
    heat_component = float(np.nanmean(heat_island_proxy)) if heat_island_proxy is not None else float(density[current].mean()) if current.any() else 0.0

    score = (
        45 * np.clip(growth_pressure * 4, 0, 1)
        + 25 * np.clip(fragmentation_proxy * 8, 0, 1)
        + 15 * np.clip(population_component, 0, 1)
        + 15 * np.clip(heat_component, 0, 1)
    )
    return {
        "severity_score": round(float(score), 2),
        "growth_pressure": round(growth_pressure, 4),
        "fragmentation_proxy": round(fragmentation_proxy, 4),
        "population_pressure_proxy": round(population_component, 4),
        "heat_island_proxy": round(heat_component, 4),
    }
