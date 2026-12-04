# Deployment Guide

## What Can Be Deployed Now

You can deploy the dashboard and API immediately with the built-in demo/baseline workflow. This shows the full interface, city comparison, sprawl scoring, and map outputs.

For real satellite views, place compatible Pune or Surat GeoTIFFs in `data/raw/gee_exports`. Training checkpoints are evaluated separately and are not wired into dashboard/API inference. See [fixture checks and cache behavior](portfolio-upgrade.md).

## Local Docker Deployment

```powershell
cd "C:\Users\piyu1\OneDrive\Documents\New project\urban-sprawl-ai"
docker compose up --build
```

Open:

- Dashboard: http://localhost:8501
- API docs: http://localhost:8000/docs

## Local Python Deployment

```powershell
cd "C:\Users\piyu1\OneDrive\Documents\New project\urban-sprawl-ai"
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
streamlit run src/urban_sprawl/dashboard.py
```

In another terminal:

```powershell
.\.venv\Scripts\activate
uvicorn src.urban_sprawl.api:app --host 0.0.0.0 --port 8000
```

## Real Dataset Workflow

1. Generate Earth Engine scripts:

```powershell
python scripts/generate_gee_exports.py
```

2. Open Google Earth Engine and run scripts from `data/gee_exports`.
3. Export GeoTIFFs to Google Drive.
4. Download `.tif` files into `data/raw/gee_exports`.
5. Prepare train/validation tiles:

```powershell
python scripts/prepare_gee_tiles.py --export-dir data/raw/gee_exports --output-dir data/processed/tiles --tile-size 128
```

6. Train model comparison:

```powershell
python scripts/train_real_models.py --tiles-dir data/processed/tiles --epochs 20 --batch-size 8
```

7. Run the dashboard/API again. The trained checkpoints will be in `models/`.

## Cloud Options

For easiest public demo deployment, deploy the Streamlit dashboard. For production, deploy the API and dashboard as separate services using Docker.

Recommended paths:

- Streamlit Community Cloud: easiest dashboard demo, but large geospatial dependencies and model files may need trimming.
- Render, Railway, Fly.io, Azure App Service, AWS ECS, or Google Cloud Run: better for Docker deployment.
- Hugging Face Spaces: good for ML demos, especially Streamlit apps.

## Files To Include In Deployment

Keep:

- `src/`
- `configs/`
- `requirements.txt`
- `Dockerfile`
- `Dockerfile.api`
- `docker-compose.yml`
- `models/baseline_model.json`
- trained `models/*.pt` if available

Usually exclude:

- `.venv/`
- `.pytest_cache/`
- very large raw GeoTIFFs
- temporary training tiles unless your deployment needs them

## What You Need From Your End

- A Google Earth Engine account.
- Permission to access Sentinel-2, Dynamic World, Landsat, WorldPop, and VIIRS datasets in Earth Engine.
- Enough Google Drive space for exported city GeoTIFFs.
- A machine or cloud instance with enough RAM for training. GPU is recommended for real model training.
- Optional: Docker Desktop if deploying locally with Docker.
