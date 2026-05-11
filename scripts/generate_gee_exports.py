from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.urban_sprawl.data_catalog import INDIAN_CITIES
from src.urban_sprawl.gee_export import earth_engine_export_script


def main() -> None:
    output_dir = Path("data/gee_exports")
    output_dir.mkdir(parents=True, exist_ok=True)
    for city in INDIAN_CITIES:
        script = earth_engine_export_script(city.name, 2016, 2025)
        output_path = output_dir / f"{city.name.lower().replace(' ', '_')}_export.js"
        output_path.write_text(script, encoding="utf-8")
    print(f"Wrote {len(INDIAN_CITIES)} Earth Engine export scripts to {output_dir}")


if __name__ == "__main__":
    main()
