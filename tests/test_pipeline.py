from src.urban_sprawl.pipeline import run_demo_pipeline


def test_demo_pipeline_runs(tmp_path, monkeypatch):
    from src.urban_sprawl import pipeline

    config = pipeline.load_config()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(pipeline, "load_config", lambda: config)
    result = run_demo_pipeline()

    assert result["segmentation_shape"][0] > 1
    assert result["risk_shape"][0] > 0
    assert result["metrics"]["final_urban_pixels"] >= result["metrics"]["initial_urban_pixels"]
    assert result["metrics"]["newly_urban_pixels"] >= 0

