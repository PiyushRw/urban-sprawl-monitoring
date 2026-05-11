from pydantic import BaseModel, Field


class AnalysisRequest(BaseModel):
    area_name: str = Field("Bengaluru", examples=["Bengaluru"])
    start_year: int = Field(2016, ge=2015, examples=[2016])
    end_year: int = Field(2025, ge=2015, examples=[2025])
    image_source: str = Field("dynamic_world_sentinel2", examples=["dynamic_world_sentinel2", "sentinel2_sr", "landsat_c2_l2"])


class GrowthMetrics(BaseModel):
    initial_urban_pixels: int
    final_urban_pixels: int
    newly_urban_pixels: int
    growth_percent: float
    risk_pixels: int
    severity_score: float
    growth_pressure: float
    fragmentation_proxy: float
    population_pressure_proxy: float
    heat_island_proxy: float


class AnalysisResponse(BaseModel):
    area_name: str
    status: str
    metrics: GrowthMetrics
    dataset_source: str = "Dynamic World V1 with Sentinel-2"
