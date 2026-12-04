from pathlib import Path
import json
from hashlib import sha256
import re

import numpy as np

from .change_detection import built_up_masks, growth_metrics, urban_density_heatmap
from .config import ensure_data_dirs, load_config
from .data_catalog import INDIAN_CITIES, dataset_documentation
from .demo_data import create_mock_temporal_stack
from .forecasting import forecast_risk_from_trend, high_risk_zones
from .preprocessing import normalize_stack
from .real_data import load_real_city_stack
from .segmentation import BaselineSegmenter, segment_stack
from .sprawl_scoring import edge_expansion_score, sprawl_severity_score


def _slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def _cache_key(city_name, prediction_year, config, real_stack):
    digest = sha256(json.dumps([1, city_name, prediction_year, config], sort_keys=True).encode())
    if real_stack is not None:
        digest.update(json.dumps([real_stack.bounds, real_stack.years]).encode())
        for array in (real_stack.image_stack, real_stack.segmentation_stack, real_stack.built_probability_stack):
            digest.update(json.dumps([array.shape, array.dtype.str]).encode())
            digest.update(np.ascontiguousarray(array))
    return digest.hexdigest()


def _cached_pipeline_result(output_dir: Path, city_name: str, prediction_year: int) -> dict[str, object] | None:
    required = [
        output_dir / "segmentation_stack.npy",
        output_dir / "risk_map.npy",
        output_dir / "density_heatmap.npy",
        output_dir / "edge_expansion_score.npy",
        output_dir / "built_up_masks.npy",
        output_dir / "image_stack.npy",
        output_dir / "metrics.json",
        output_dir / "run_metadata.json",
    ]
    if not all(path.exists() for path in required):
        return None

    try:
        segmentation_stack = np.load(output_dir / "segmentation_stack.npy", mmap_mode="r")
        risk_map = np.load(output_dir / "risk_map.npy", mmap_mode="r")
        metrics = json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))
        metadata = json.loads((output_dir / "run_metadata.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, EOFError):
        return None

    return {
        "city_name": city_name,
        "prediction_year": prediction_year,
        "metrics": metrics,
        "segmentation_shape": tuple(segmentation_stack.shape),
        "risk_shape": tuple(risk_map.shape),
        "output_dir": str(output_dir),
        "source_type": metadata.get("source_type", "cached_real_outputs"),
        "map_bounds": tuple(metadata["map_bounds"]) if metadata.get("map_bounds") else None,
        "years": tuple(metadata.get("years", [])),
        "dataset_sources": dataset_documentation(),
    }


def run_demo_pipeline(city_name: str = "Bengaluru", prediction_year: int = 2030) -> dict[str, object]:
    config = load_config()
    ensure_data_dirs(config)
    real_stack = load_real_city_stack(city_name)
    key = _cache_key(city_name, prediction_year, config, real_stack)
    output_dir = Path(config["data"]["output_dir"]) / "runs" / _slugify(city_name) / key
    cached_result = _cached_pipeline_result(output_dir, city_name, prediction_year)
    if cached_result is not None:
        return cached_result

    if real_stack is None:
        stack = create_mock_temporal_stack(
            time_steps=config["data"]["time_steps"],
            size=config["data"]["image_size"],
            city_name=city_name,
        )
        normalized_stack = normalize_stack(stack)

        segmenter = BaselineSegmenter(
            urban_threshold=config["segmentation"]["urban_threshold"]
        )
        segmentation_stack = segment_stack(normalized_stack, segmenter)
        built_probability_stack = None
        map_bounds = None
        source_type = "calibrated_demo"
        years = tuple(config.get("study_area", {}).get("years", []))
    else:
        normalized_stack = real_stack.image_stack
        segmentation_stack = real_stack.segmentation_stack
        built_probability_stack = real_stack.built_probability_stack
        map_bounds = real_stack.bounds
        source_type = "real_sentinel2_dynamic_world"
        years = real_stack.years

    masks = built_up_masks(segmentation_stack)
    metrics = growth_metrics(masks)
    base_year = max(years or config.get("study_area", {}).get("years", [2025]))
    horizon_steps = max(1, int(round((prediction_year - base_year) / 5)))
    risk_map = forecast_risk_from_trend(masks, horizon_steps=horizon_steps)
    if built_probability_stack is not None:
        recent_probability_gain = np.maximum(0, np.diff(built_probability_stack, axis=0)).mean(axis=0)
        probability_risk = np.clip(
            built_probability_stack[-1] + recent_probability_gain * horizon_steps,
            0,
            1,
        )
        risk_map = np.maximum(risk_map * 0.78, probability_risk)
    risk_zones = high_risk_zones(
        risk_map, threshold=config["forecasting"]["risk_threshold"]
    )
    metrics["risk_pixels"] = int(risk_zones.sum())
    severity = sprawl_severity_score(masks)
    metrics.update(severity)

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "run_metadata.json").unlink(missing_ok=True)
    np.save(output_dir / "segmentation_stack.npy", segmentation_stack)
    np.save(output_dir / "built_up_masks.npy", masks)
    np.save(output_dir / "risk_map.npy", risk_map)
    np.save(output_dir / "density_heatmap.npy", urban_density_heatmap(masks[-1]))
    np.save(output_dir / "edge_expansion_score.npy", edge_expansion_score(masks[-2], masks[-1]))
    np.save(output_dir / "image_stack.npy", normalized_stack)
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (output_dir / "run_metadata.json").write_text(
        json.dumps(
            {
                "source_type": source_type,
                "map_bounds": map_bounds,
                "years": years,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return {
        "city_name": city_name,
        "prediction_year": prediction_year,
        "metrics": metrics,
        "segmentation_shape": segmentation_stack.shape,
        "risk_shape": risk_map.shape,
        "output_dir": str(output_dir),
        "source_type": source_type,
        "map_bounds": map_bounds,
        "years": years,
        "dataset_sources": dataset_documentation(),
    }


def run_india_city_comparison(city_names: list[str] | None = None, prediction_year: int = 2030) -> dict[str, object]:
    selected = city_names or [city.name for city in INDIAN_CITIES[:5]]
    city_results = [run_demo_pipeline(city_name=name, prediction_year=prediction_year) for name in selected]
    ranking = sorted(
        (
            {
                "city": result["city_name"],
                "growth_percent": result["metrics"]["growth_percent"],
                "severity_score": result["metrics"]["severity_score"],
                "risk_pixels": result["metrics"]["risk_pixels"],
            }
            for result in city_results
        ),
        key=lambda row: row["severity_score"],
        reverse=True,
    )
    return {
        "country": "India",
        "cities": selected,
        "prediction_year": prediction_year,
        "ranking": ranking,
        "dataset_sources": dataset_documentation(),
    }


if __name__ == "__main__":
    result = run_india_city_comparison()
    print("India urban sprawl comparison completed.")
    print(result)
