# Portfolio upgrade: Urban Sprawl Monitoring

Local branch: `portfolio-upgrade`. Run from the clone root with Python 3.12:

```bash
python -m pip install -r requirements.deploy.txt pytest rasterio playwright
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m playwright install chromium
python -m pytest -q tests
python -m pytest -q tests/browser_smoke.py
python -m streamlit run src/urban_sprawl/dashboard.py --server.port 8501
```

The browser test launches its own localhost server in an empty temporary directory and uses the synthetic demo. Linux CI installs browser system dependencies with `python -m playwright install --with-deps chromium`.

- **Forecasts:** run outputs live under ignored `data/outputs/runs/<city>/<key>/`. The key includes city, projection year, configuration, an algorithm/cache version, and the contents/geography/years of any real input stack. Bump the version in `_cache_key` when changing the algorithm. Real GeoTIFFs are loaded before fingerprinting; the cache skips forecast/output computation, not raster reads. Legacy city directories are untouched and not reused: they do not reliably identify the requested forecast. Remove the `runs` directory to reclaim space.
- **Checkpoints:** training writes architecture, input channels, class count and label offset. Inference accepts `(4, 1)` or `(5, 0)` and restores project IDs. Older trainer checkpoints with class/offset metadata but no channel count use four bands. For default prepared tiles, provide B2/B3/B4/B8 in that order. Training checkpoints are not used by the Streamlit baseline/Dynamic World path.
- **Validation:** regenerate existing random splits into a dedicated output directory with `python scripts/prepare_gee_tiles.py --export-dir data/raw/gee_exports --output-dir data/processed/spatial_tiles --val-fraction 0.2`, then run `python scripts/train_real_models.py --tiles-dir data/processed/spatial_tiles --models-dir models/spatial_holdout`. Each validation city is held out across exports/years; at least two usable cities are required. The split trusts export city identifiers, not raster overlap checks, and the tile proportion may differ from the city proportion. Old score files/checkpoints were not replaced.
- **Transition metrics:** `evaluate_change_detection_files` takes matching binary built-up time stacks. It scores the first-to-last four-way transition, and reports gain/loss precision, recall, F1 and support. Background can dominate accuracy; report gain/loss support and F1 alongside it. No claim of real-world forecast accuracy follows from fixture tests.
