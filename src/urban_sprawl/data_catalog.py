from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CityArea:
    name: str
    state_or_region: str
    center_lat: float
    center_lon: float
    buffer_km: int
    growth_context: str


@dataclass(frozen=True)
class DatasetSource:
    key: str
    name: str
    url: str
    provider: str
    resolution: str
    temporal_coverage: str
    labels: str
    methodology: str
    role: str


INDIAN_CITIES: tuple[CityArea, ...] = (
    CityArea("Delhi NCR", "Delhi, Haryana, Uttar Pradesh", 28.6139, 77.2090, 45, "Polycentric expansion across Gurugram, Noida, Ghaziabad, Faridabad, and outer Delhi."),
    CityArea("Mumbai", "Maharashtra", 19.0760, 72.8777, 40, "Dense coastal megacity and metropolitan fringe growth."),
    CityArea("Kolkata", "West Bengal", 22.5726, 88.3639, 35, "Eastern metropolitan expansion around peri-urban transport corridors."),
    CityArea("Bengaluru", "Karnataka", 12.9716, 77.5946, 35, "IT corridor and peri-urban growth toward Whitefield, Sarjapur, and north Bengaluru."),
    CityArea("Chennai", "Tamil Nadu", 13.0827, 80.2707, 35, "Growth along OMR, GST Road, Sriperumbudur industrial belt, and northern port-linked corridors."),
    CityArea("Hyderabad", "Telangana", 17.3850, 78.4867, 35, "Growth around HITEC City, ORR corridors, airport axis, and western suburbs."),
    CityArea("Pune", "Maharashtra", 18.5204, 73.8567, 30, "Expansion along Hinjewadi, Pimpri-Chinchwad, Wagholi, and industrial corridors."),
    CityArea("Ahmedabad", "Gujarat", 23.0225, 72.5714, 32, "Built-up spread around SG Highway, GIFT City influence zone, and peri-urban villages."),
    CityArea("Surat", "Gujarat", 21.1702, 72.8311, 28, "Industrial and residential expansion along river and coastal growth axes."),
    CityArea("Jaipur", "Rajasthan", 26.9124, 75.7873, 30, "Urban expansion around ring roads and peripheral development."),
    CityArea("Lucknow", "Uttar Pradesh", 26.8467, 80.9462, 30, "Capital-city expansion along transport and institutional corridors."),
    CityArea("Kochi", "Kerala", 9.9312, 76.2673, 25, "Coastal urban growth across a fragmented water-linked landscape."),
)


DATASET_SOURCES: tuple[DatasetSource, ...] = (
    DatasetSource(
        key="dynamic_world_sentinel2",
        name="Dynamic World V1 with Sentinel-2 L1C",
        url="https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_DYNAMICWORLD_V1",
        provider="Google, World Resources Institute, National Geographic Society, Copernicus Sentinel-2",
        resolution="10 m",
        temporal_coverage="2015-06-27 to near present",
        labels="water, trees, grass, flooded vegetation, crops, shrub/scrub, built, bare, snow/ice with class probabilities",
        methodology="Deep-learning land-cover labels generated for cloud-filtered Sentinel-2 scenes; top class probability can be thresholded for reliable masks.",
        role="Primary source for temporal land-use labels and built-up masks over Indian city regions.",
    ),
    DatasetSource(
        key="sentinel2_sr",
        name="Sentinel-2 Surface Reflectance Harmonized",
        url="https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED",
        provider="European Union Copernicus programme via Google Earth Engine",
        resolution="10 m, 20 m, and 60 m bands",
        temporal_coverage="2017 to near present",
        labels="Multispectral reflectance; labels supplied by Dynamic World or custom annotation.",
        methodology="Cloud-filtered annual composites are generated from visible, NIR, and SWIR bands.",
        role="Primary imagery input for segmentation training and inference.",
    ),
    DatasetSource(
        key="sentinel2_toa",
        name="Sentinel-2 Harmonized TOA fallback",
        url="https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_HARMONIZED",
        provider="European Union Copernicus programme via Google Earth Engine",
        resolution="10 m, 20 m, and 60 m bands",
        temporal_coverage="2015 to near present",
        labels="Multispectral top-of-atmosphere reflectance.",
        methodology="Used as a fallback for earlier years when surface reflectance is not available.",
        role="Keeps 2016 exports usable for temporal urban sprawl comparison.",
    ),
    DatasetSource(
        key="landsat_c2_l2",
        name="Landsat 8/9 Collection 2 Level-2",
        url="https://developers.google.com/earth-engine/datasets/catalog/LANDSAT_LC08_C02_T1_L2",
        provider="USGS/NASA via Google Earth Engine",
        resolution="30 m multispectral",
        temporal_coverage="2013 to near present",
        labels="Multispectral reflectance; useful for longer historical trend baselines.",
        methodology="Annual cloud-masked composites with surface reflectance scaling.",
        role="Optional longer-range temporal comparison where 10 m Sentinel-2 history is insufficient.",
    ),
    DatasetSource(
        key="worldpop",
        name="WorldPop population density",
        url="https://developers.google.com/earth-engine/datasets/catalog/WorldPop_GP_100m_pop",
        provider="WorldPop via Google Earth Engine",
        resolution="100 m",
        temporal_coverage="Annual gridded population estimates",
        labels="Estimated population counts per grid cell.",
        methodology="Population modelling from census, administrative, settlement, and geospatial covariates.",
        role="Proxy driver for explainable sprawl severity and pressure scoring.",
    ),
    DatasetSource(
        key="viirs_nighttime_lights",
        name="VIIRS monthly nighttime lights",
        url="https://developers.google.com/earth-engine/datasets/catalog/NOAA_VIIRS_DNB_MONTHLY_V1_VCMCFG",
        provider="NOAA via Google Earth Engine",
        resolution="15 arc seconds",
        temporal_coverage="2012 to near present",
        labels="Nighttime radiance.",
        methodology="Monthly cloud-free visible infrared imaging radiometer composites.",
        role="Proxy for economic activity and urban intensity in explainability analysis.",
    ),
)


CLASS_MAPPING = {
    "Dynamic World built": "urban",
    "Dynamic World trees/grass/crops/shrub": "vegetation",
    "Dynamic World water": "water",
    "Dynamic World bare": "barren",
    "OpenEarthMap building/developed space/road": "urban",
    "OpenEarthMap tree/agriculture/rangeland": "vegetation",
    "OpenEarthMap water": "water",
    "OpenEarthMap bareland": "barren",
}


def city_names() -> list[str]:
    return [city.name for city in INDIAN_CITIES]


def get_city(name: str) -> CityArea:
    normalized = name.casefold()
    for city in INDIAN_CITIES:
        if city.name.casefold() == normalized:
            return city
    raise ValueError(f"Unsupported city '{name}'. Choose one of: {', '.join(city_names())}.")


def dataset_documentation() -> list[dict[str, str]]:
    return [source.__dict__.copy() for source in DATASET_SOURCES]
