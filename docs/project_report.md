# Research-Style Project Report

## Title

Satellite Image Segmentation for Urban Sprawl Monitoring in India

## Problem Statement

Indian metropolitan regions are expanding through dense infill, corridor growth, peri-urban conversion, and fragmented edge development. Manual map interpretation and delayed planning surveys are too slow for fast-growing regions. This project performs semantic segmentation of multi-temporal satellite imagery to identify urban, vegetation, water, and barren land, then detects urban sprawl over time and forecasts future growth risk.

## Geographic Scope

The study is India-only and includes Bengaluru, Delhi NCR, Hyderabad, Pune, Ahmedabad, and Chennai. These cities represent different growth forms: IT corridors, industrial corridors, NCR polycentric growth, coastal expansion, ring-road expansion, and peri-urban conversion.

## Dataset Documentation

| Source | Resolution | Labels | Role |
|---|---:|---|---|
| Dynamic World V1 | 10 m | water, trees, grass, crops, built, bare, and others | Primary temporal labels and built-up masks |
| Sentinel-2 SR Harmonized | 10/20/60 m | Multispectral reflectance | Primary imagery for segmentation |
| Landsat 8/9 C2 L2 | 30 m | Multispectral reflectance | Longer historical comparison |
| OpenEarthMap | 0.25-0.5 m | building, road, developed space, tree, water, bareland, agriculture, rangeland | Auxiliary pretraining/fine-tuning |
| WorldPop | 100 m | population estimates | Population pressure proxy |
| VIIRS nighttime lights | 15 arc seconds | radiance | Economic activity and explainability proxy |

Dynamic World is preferred because it is Sentinel-2 derived, 10 m, global, multi-temporal from mid-2015 onward, and provides class probabilities plus labels. The project remaps Dynamic World labels into urban, vegetation, water, and barren classes.

## Preprocessing Pipeline

1. Select city boundary using centroid buffer or administrative boundary.
2. Build annual cloud-filtered Sentinel-2 composites.
3. Join or align Dynamic World labels by year.
4. Remap labels into project classes.
5. Normalize spectral bands.
6. Tile imagery and masks into fixed-size patches.
7. Apply augmentations: flips, 90-degree rotations, and brightness jitter.
8. Export GIS-compatible masks and heatmaps where georeferencing is available.

## Model Design

The project compares at least two segmentation architectures:

- Attention U-Net: CNN encoder-decoder with attention gates for sharper urban boundary focus.
- DeepLabV3+-style lightweight model: atrous multi-scale fusion for mixed-density urban textures.

The baseline rule segmenter remains available for local demos before large imagery is downloaded.

## Novelty

- Multi-temporal urban change detection between Indian city/year stacks.
- Attention-based segmentation and multi-scale feature fusion.
- Population and nighttime-light compatible explainability layer.
- Urban heat island proxy from built-up density.
- Sprawl severity score for city planner prioritization.
- Dashboard with city comparison, timeline selection, density maps, risk maps, and expansion-edge maps.

## Evaluation

Segmentation metrics:

- IoU
- Dice score
- Pixel accuracy
- Precision, recall, F1

Change metrics:

- Built-up pixel gain
- Growth percentage
- Expansion-edge score
- Change detection accuracy
- Sprawl severity score

## Expected Outputs

- Land-use segmentation maps
- Built-up masks
- Urban growth heatmaps
- Future risk maps for 2030 and 2035 planning horizons
- Cross-city sprawl severity ranking
- GIS-compatible GeoTIFF outputs
- API responses and dashboard visualizations

## Useful Dataset Links

- [Dynamic World V1](https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_DYNAMICWORLD_V1)
- [Sentinel-2 SR Harmonized](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED)
- [Landsat 8 C2 L2](https://developers.google.com/earth-engine/datasets/catalog/LANDSAT_LC08_C02_T1_L2)
- [OpenEarthMap](https://open-earth-map.org/overview.html)
- [WorldPop](https://developers.google.com/earth-engine/datasets/catalog/WorldPop_GP_100m_pop)
- [VIIRS Nighttime Lights](https://developers.google.com/earth-engine/datasets/catalog/NOAA_VIIRS_DNB_MONTHLY_V1_VCMCFG)
