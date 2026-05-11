param(
    [string]$ExportDir = "data/raw/gee_exports",
    [string]$TilesDir = "data/processed/tiles",
    [int]$TileSize = 128,
    [int]$Epochs = 20,
    [int]$BatchSize = 8
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    uv venv --python 3.12
}

& ".\.venv\Scripts\python.exe" -m pip install -r requirements.txt
& ".\.venv\Scripts\python.exe" scripts\generate_gee_exports.py

if (-not (Test-Path $ExportDir)) {
    New-Item -ItemType Directory -Path $ExportDir | Out-Null
}

$exports = Get-ChildItem -Path $ExportDir -Filter *.tif -ErrorAction SilentlyContinue
if (-not $exports) {
    Write-Host "Earth Engine scripts are ready in data/gee_exports."
    Write-Host "Run one or more scripts in Google Earth Engine, download the exported .tif files, place them in $ExportDir, then rerun this script."
    exit 0
}

& ".\.venv\Scripts\python.exe" scripts\prepare_gee_tiles.py --export-dir $ExportDir --output-dir $TilesDir --tile-size $TileSize
& ".\.venv\Scripts\python.exe" scripts\train_real_models.py --tiles-dir $TilesDir --epochs $Epochs --batch-size $BatchSize
& ".\.venv\Scripts\python.exe" -m pytest -q
