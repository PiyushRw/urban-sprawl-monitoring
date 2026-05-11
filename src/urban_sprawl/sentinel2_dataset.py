from __future__ import annotations

import csv
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class SentinelCity:
    name: str
    state_or_region: str
    center_lat: float
    center_lon: float
    buffer_km: int
    notes: str


@dataclass(frozen=True)
class SentinelDatasetSpec:
    years: tuple[int, ...] = (2016, 2019, 2022, 2025)
    cloud_percent: int = 25
    start_month: int = 1
    end_month: int = 12
    scale_m: int = 10
    bands: tuple[str, ...] = ("B2", "B3", "B4", "B8", "B11", "B12")
    indices: tuple[str, ...] = ("NDVI", "NDBI", "MNDWI")


MAJOR_INDIAN_CITIES: tuple[SentinelCity, ...] = (
    SentinelCity("Delhi NCR", "Delhi, Haryana, Uttar Pradesh", 28.6139, 77.2090, 45, "National capital region with multi-nodal expansion."),
    SentinelCity("Mumbai", "Maharashtra", 19.0760, 72.8777, 40, "Dense coastal megacity and metropolitan fringe growth."),
    SentinelCity("Kolkata", "West Bengal", 22.5726, 88.3639, 35, "Eastern metropolitan expansion around peri-urban corridors."),
    SentinelCity("Bengaluru", "Karnataka", 12.9716, 77.5946, 35, "IT corridor growth toward Whitefield, Sarjapur, and northern suburbs."),
    SentinelCity("Chennai", "Tamil Nadu", 13.0827, 80.2707, 35, "Growth along OMR, GST Road, and industrial corridors."),
    SentinelCity("Hyderabad", "Telangana", 17.3850, 78.4867, 35, "Expansion around HITEC City, ORR, and the airport axis."),
    SentinelCity("Pune", "Maharashtra", 18.5204, 73.8567, 30, "Growth around Hinjewadi, Pimpri-Chinchwad, and Wagholi."),
    SentinelCity("Ahmedabad", "Gujarat", 23.0225, 72.5714, 32, "Spread around SG Highway, GIFT City influence zone, and peri-urban villages."),
    SentinelCity("Surat", "Gujarat", 21.1702, 72.8311, 28, "Industrial and residential expansion along river/coastal growth axes."),
    SentinelCity("Jaipur", "Rajasthan", 26.9124, 75.7873, 30, "Urban expansion around ring roads and peripheral development."),
    SentinelCity("Lucknow", "Uttar Pradesh", 26.8467, 80.9462, 30, "Capital-city expansion along transport and institutional corridors."),
    SentinelCity("Kochi", "Kerala", 9.9312, 76.2673, 25, "Coastal urban growth across a fragmented water-linked landscape."),
)


def slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def city_lookup(names: list[str] | None = None) -> tuple[SentinelCity, ...]:
    if not names:
        return MAJOR_INDIAN_CITIES
    wanted = {name.casefold() for name in names}
    cities = tuple(city for city in MAJOR_INDIAN_CITIES if city.name.casefold() in wanted)
    missing = sorted(wanted - {city.name.casefold() for city in cities})
    if missing:
        available = ", ".join(city.name for city in MAJOR_INDIAN_CITIES)
        raise ValueError(f"Unsupported city/cities: {', '.join(missing)}. Available: {available}")
    return cities


def earth_engine_dataset_script(city: SentinelCity, spec: SentinelDatasetSpec) -> str:
    years = ", ".join(f"'{year}'" for year in spec.years)
    bands = ", ".join(f"'{band}'" for band in spec.bands)
    return f"""// Sentinel-2 urban sprawl dataset export for {city.name}, India.
// Paste into https://code.earthengine.google.com and run the export task.
var city = ee.Geometry.Point([{city.center_lon}, {city.center_lat}]).buffer({city.buffer_km * 1000});
var years = ee.List([{years}]);

function s2Collection(start, end) {{
  var sr = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
    .filterDate(start, end)
    .filterBounds(city)
    .filter(ee.Filter.lte('CLOUDY_PIXEL_PERCENTAGE', {spec.cloud_percent}))
    .select([{bands}]);

  var toa = ee.ImageCollection('COPERNICUS/S2_HARMONIZED')
    .filterDate(start, end)
    .filterBounds(city)
    .filter(ee.Filter.lte('CLOUDY_PIXEL_PERCENTAGE', {spec.cloud_percent}))
    .select([{bands}]);

  return ee.ImageCollection(ee.Algorithms.If(sr.size().gt(0), sr, toa));
}}

function annualComposite(yearLabel) {{
  yearLabel = ee.String(yearLabel);
  var year = ee.Number.parse(yearLabel);
  var start = ee.Date.fromYMD(year, {spec.start_month}, 1);
  var end = ee.Date.fromYMD(year, {spec.end_month}, 28).advance(1, 'month');
  var composite = s2Collection(start, end).median().clip(city);

  var ndvi = composite.normalizedDifference(['B8', 'B4']).rename('NDVI');
  var ndbi = composite.normalizedDifference(['B11', 'B8']).rename('NDBI');
  var mndwi = composite.normalizedDifference(['B3', 'B11']).rename('MNDWI');

  var dynamicWorld = ee.ImageCollection('GOOGLE/DYNAMICWORLD/V1')
    .filterDate(start, end)
    .filterBounds(city);
  var dwLabel = dynamicWorld.select('label').mode().rename('dw_label');
  var built = dynamicWorld.select('built').median().rename('dw_built_probability');

  return composite
    .addBands([ndvi, ndbi, mndwi, dwLabel, built])
    .toFloat()
    .set('year', year)
    .set('city', '{city.name}')
    .set('system:index', yearLabel);
}}

var stack = ee.ImageCollection(years.map(annualComposite));
var image = stack.toBands();

Map.centerObject(city, 10);
Map.addLayer(stack.first(), {{bands: ['B4', 'B3', 'B2'], min: 0, max: 3000}}, '{city.name} RGB');
Map.addLayer(stack.first().select('dw_built_probability'), {{min: 0, max: 1, palette: ['000000', 'ff2d2d']}}, 'Built probability');
print('{city.name} Sentinel-2 annual stack', stack);

Export.image.toDrive({{
  image: image,
  description: '{slugify(city.name)}_sentinel2_urban_sprawl_{spec.years[0]}_{spec.years[-1]}',
  folder: 'urban_sprawl_india_sentinel2',
  region: city,
  scale: {spec.scale_m},
  maxPixels: 1e13
}});
"""


def write_dataset_files(
    output_dir: str | Path,
    cities: tuple[SentinelCity, ...],
    spec: SentinelDatasetSpec,
) -> dict[str, object]:
    output_path = Path(output_dir)
    scripts_path = output_path / "gee_scripts"
    output_path.mkdir(parents=True, exist_ok=True)
    scripts_path.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, object]] = []
    for city in cities:
        script_file = scripts_path / f"{slugify(city.name)}_sentinel2_export.js"
        script_file.write_text(earth_engine_dataset_script(city, spec), encoding="utf-8")
        for year in spec.years:
            records.append(
                {
                    "city": city.name,
                    "state_or_region": city.state_or_region,
                    "year": year,
                    "center_lat": city.center_lat,
                    "center_lon": city.center_lon,
                    "buffer_km": city.buffer_km,
                    "scale_m": spec.scale_m,
                    "cloud_percent_max": spec.cloud_percent,
                    "bands": "|".join(spec.bands),
                    "indices": "|".join(spec.indices),
                    "label_bands": "dw_label|dw_built_probability",
                    "export_script": str(script_file.as_posix()),
                    "notes": city.notes,
                }
            )

    manifest_path = output_path / "sentinel2_urban_sprawl_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    spec_path = output_path / "dataset_spec.json"
    spec_payload = {
        "dataset": "Sentinel-2 urban sprawl image composites for major Indian cities",
        "source_collections": [
            "COPERNICUS/S2_SR_HARMONIZED",
            "COPERNICUS/S2_HARMONIZED fallback for years where SR is unavailable",
            "GOOGLE/DYNAMICWORLD/V1 labels",
        ],
        "spec": asdict(spec),
        "cities": [asdict(city) for city in cities],
    }
    spec_path.write_text(json.dumps(spec_payload, indent=2), encoding="utf-8")

    return {
        "cities": len(cities),
        "years": len(spec.years),
        "records": len(records),
        "manifest": str(manifest_path),
        "spec": str(spec_path),
        "scripts_dir": str(scripts_path),
    }
