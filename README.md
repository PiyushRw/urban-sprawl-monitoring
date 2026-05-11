# Satellite Image Segmentation for Urban Sprawl Monitoring in India

End-to-end GeoAI project for detecting, segmenting, comparing, and forecasting urban expansion patterns across rapidly growing Indian cities using multi-temporal satellite imagery.

## Scope

The study is restricted to India and focuses on Bengaluru, Delhi NCR, Hyderabad, Pune, Ahmedabad, and Chennai. The workflow compares annual or multi-year imagery from 2016, 2019, 2022, and 2025, then estimates future expansion risk for 2030 and 2035.

## Dataset Strategy

Primary dataset: [Dynamic World V1](https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_DYNAMICWORLD_V1), a 10 m Sentinel-2 derived land-use/land-cover dataset with class probabilities and labels from mid-2015 onward. It supplies temporal built-up, vegetation, water, and bare-ground labels.

Imagery source: [Sentinel-2 Surface Reflectance Harmonized](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED), used for multispectral RGB, NIR, and SWIR composites.

Auxiliary sources:

- [Landsat 8/9 Collection 2 Level-2](https://developers.google.com/earth-engine/datasets/catalog/LANDSAT_LC08_C02_T1_L2) for longer 30 m historical trends.
- [OpenEarthMap](https://open-earth-map.org/overview.html) for high-resolution segmentation pretraining with building, road, developed-space, vegetation, water, and bareland labels.
- [WorldPop](https://developers.google.com/earth-engine/datasets/catalog/WorldPop_GP_100m_pop) for population pressure.
- [VIIRS nighttime lights](https://developers.google.com/earth-engine/datasets/catalog/NOAA_VIIRS_DNB_MONTHLY_V1_VCMCFG) for economic activity and explainability proxies.

The project automatically documents source, resolution, label mapping, preprocessing, and role through `src/urban_sprawl/data_catalog.py` and the dashboard dataset panel.

## Land-Use Classes

| ID | Class | Meaning |
|---:|---|---|
| 0 | background | No-data or unclassified |
| 1 | urban | Built-up area, buildings, roads, developed space |
| 2 | vegetation | Trees, grass, crops, shrub/scrub, agriculture |
| 3 | water | Rivers, lakes, ponds, reservoirs |
| 4 | barren | Bare land, exposed soil, open ground |

## Research Contribution

- Attention U-Net and lightweight DeepLabV3+-style multi-scale fusion model comparison.
- Temporal change detection for built-up expansion between years.
- Sprawl severity score combining growth pressure, fragmented edge growth, population pressure proxy, and urban heat island proxy.
- Future growth risk map for city planners.
- Streamlit GeoAI dashboard with timeline-style city analysis and cross-city ranking.
- GIS-compatible GeoTIFF read/write helpers for downstream GIS systems.

## Project Structure

```text
urban-sprawl-ai/
  configs/default.yaml
  data/
    gee_exports/
    outputs/
  docs/
    project_report.md
    system_architecture.md
  notebooks/
    evaluation_notebook.ipynb
  scripts/
    generate_gee_exports.py
  src/urban_sprawl/
    api.py
    change_detection.py
    data_catalog.py
    dashboard.py
    evaluation.py
    forecasting.py
    gee_export.py
    metrics.py
    models.py
    pipeline.py
    preprocessing.py
    segmentation.py
    sprawl_scoring.py
    training.py
  tests/test_pipeline.py
```

## Quick Start

```powershell
pip install -r requirements.txt
python -m src.urban_sprawl.pipeline
pytest
```

Start the dashboard:

```powershell
streamlit run src/urban_sprawl/dashboard.py
```

Start the API:

```powershell
uvicorn src.urban_sprawl.api:app --reload
```

Docker deployment:

```powershell
docker compose up --build
```

Then open the dashboard at `http://localhost:8501` and API docs at `http://localhost:8000/docs`.

Generate Google Earth Engine export scripts:

```powershell
python scripts/generate_gee_exports.py
```

Create a broader Sentinel-2 dataset catalog for major Indian cities:

```powershell
python scripts/create_sentinel2_dataset.py
```

This writes `data/sentinel2_dataset/sentinel2_urban_sprawl_manifest.csv`,
`data/sentinel2_dataset/dataset_spec.json`, and Google Earth Engine scripts under
`data/sentinel2_dataset/gee_scripts/`. The default dataset covers Delhi NCR,
Mumbai, Kolkata, Bengaluru, Chennai, Hyderabad, Pune, Ahmedabad, Surat, Jaipur,
Lucknow, and Kochi for 2016, 2019, 2022, and 2025. Each export includes
Sentinel-2 visible, NIR, and SWIR bands plus NDVI, NDBI, MNDWI, Dynamic World
label, and built-up probability bands.

Prepare downloaded Google Earth Engine GeoTIFFs for model training:

```powershell
python scripts/prepare_gee_tiles.py --export-dir data/raw/gee_exports --output-dir data/processed/tiles --tile-size 128
```

Train the real-data model comparison:

```powershell
python scripts/train_real_models.py --tiles-dir data/processed/tiles --epochs 20 --batch-size 8
```

One-command real-data helper for Windows PowerShell:

```powershell
.\scripts\run_real_workflow.ps1
```

On the first run it creates Earth Engine scripts and pauses if no downloaded `.tif` exports are present. After you download exports into `data/raw/gee_exports`, rerun the same command to tile, train, evaluate, and save checkpoints.

## Training Workflow

1. Export city/year stacks from Google Earth Engine using `scripts/generate_gee_exports.py`.
2. Download exported `.tif` files from Google Drive into `data/raw/gee_exports`.
3. Run `scripts/prepare_gee_tiles.py` to convert Dynamic World labels, normalize Sentinel-2 bands, and create train/validation tiles.
4. Run `scripts/train_real_models.py` to compare Attention U-Net and DeepLabV3+-style models.
5. Evaluate IoU, Dice, pixel accuracy, precision, recall, F1, and change detection accuracy.
6. Save checkpoints under `models/` and serve the best one with `DeepLearningSegmenter`.

The included demo pipeline runs without large downloads by generating deterministic India city-like temporal satellite stacks. Real training uses the documented public datasets above.

Deployment details are in `docs/deployment.md`.
