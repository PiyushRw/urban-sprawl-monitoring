from fastapi import FastAPI

from .pipeline import run_demo_pipeline, run_india_city_comparison
from .schemas import AnalysisRequest, AnalysisResponse, GrowthMetrics


app = FastAPI(
    title="Urban Sprawl AI API",
    description="API for satellite-image segmentation, urban expansion detection, and predictive monitoring.",
    version="0.1.0",
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/analyze", response_model=AnalysisResponse)
def analyze(request: AnalysisRequest) -> AnalysisResponse:
    result = run_demo_pipeline(city_name=request.area_name)
    metrics = GrowthMetrics(**result["metrics"])
    return AnalysisResponse(
        area_name=request.area_name,
        status="completed_india_city_analysis",
        metrics=metrics,
    )


@app.get("/cities/compare")
def compare_cities() -> dict[str, object]:
    return run_india_city_comparison()
