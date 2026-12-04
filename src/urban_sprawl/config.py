from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError:
    yaml = None


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"

DEFAULT_CONFIG: dict[str, Any] = {
    "project": {"name": "urban-sprawl-ai", "version": "0.1.0"},
    "data": {
        "raw_dir": "data/raw",
        "processed_dir": "data/processed",
        "output_dir": "data/outputs",
        "image_size": 128,
        "time_steps": 4,
    },
    "study_area": {"years": [2016, 2019, 2022, 2025]},
    "classes": {
        0: "background",
        1: "urban",
        2: "vegetation",
        3: "water",
        4: "barren",
    },
    "segmentation": {
        "mode": "baseline",
        "model_architecture": "attention_unet",
        "model_path": "models/segmentation_model.pt",
        "urban_threshold": 0.62,
    },
    "forecasting": {"horizon_steps": 2, "risk_threshold": 0.55},
}


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load project configuration from YAML."""
    config_path = Path(path)
    if yaml is None or not config_path.exists():
        return DEFAULT_CONFIG
    with config_path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def ensure_data_dirs(config: dict[str, Any]) -> None:
    """Create expected data directories if they do not exist."""
    for key in ("raw_dir", "processed_dir", "output_dir"):
        Path(config["data"][key]).mkdir(parents=True, exist_ok=True)
