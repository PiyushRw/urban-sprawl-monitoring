import numpy as np
import pytest

from src.urban_sprawl import pipeline
from src.urban_sprawl.evaluation import evaluate_change_detection_files
from src.urban_sprawl.real_data import RealCityStack
from src.urban_sprawl.segmentation import DeepLearningSegmenter


def test_checkpoint_restores_project_class_ids(tmp_path):
    torch = pytest.importorskip('torch')
    from src.urban_sprawl.models import build_model

    torch.set_num_threads(1)
    model = build_model('attention_unet', 4, 4)
    for parameter in model.parameters():
        torch.nn.init.zeros_(parameter)
    model.head.bias.data[0] = 2
    path = tmp_path / 'model.pt'
    checkpoint = dict(architecture='attention_unet', num_classes=4, label_offset=1,
                      state_dict=model.state_dict())
    torch.save(checkpoint, path)
    segmenter = DeepLearningSegmenter(path)
    image = np.zeros((16, 16, 4), dtype='float32')
    assert np.all(segmenter.predict(image) == 1)
    with pytest.raises(ValueError, match='channels'):
        segmenter.predict(image[..., :3])
    torch.save({**checkpoint, 'label_offset': 2}, path)
    with pytest.raises(ValueError, match='class'):
        DeepLearningSegmenter(path).predict(image)


def test_forecast_cache_depends_on_year_config_and_source(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = dict(data=dict(raw_dir='raw', processed_dir='processed', output_dir='output',
                            time_steps=4, image_size=32), study_area=dict(years=[2016, 2019, 2022, 2025]),
                  segmentation=dict(urban_threshold=.62), forecasting=dict(risk_threshold=.55))
    monkeypatch.setattr(pipeline, 'load_config', lambda: config)
    source = [None]
    monkeypatch.setattr(pipeline, 'load_real_city_stack', lambda _: source[0])
    calls = []
    forecast = pipeline.forecast_risk_from_trend

    def counted(masks, horizon_steps):
        calls.append(horizon_steps)
        return forecast(masks, horizon_steps=horizon_steps)

    monkeypatch.setattr(pipeline, 'forecast_risk_from_trend', counted)
    first = pipeline.run_demo_pipeline('Pune', 2030)
    assert pipeline.run_demo_pipeline('Pune', 2030) == first
    second = pipeline.run_demo_pipeline('Pune', 2045)
    assert second['output_dir'] != first['output_dir']
    assert calls == [1, 4]
    config['forecasting']['risk_threshold'] = .9
    third = pipeline.run_demo_pipeline('Pune', 2045)
    assert third['output_dir'] != second['output_dir']
    source[0] = RealCityStack(np.zeros((4, 32, 32, 4)), np.ones((4, 32, 32), dtype='uint8'),
                              np.zeros((4, 32, 32)), (0., 0., 1., 1.), (2016, 2019, 2022, 2025))
    real = pipeline.run_demo_pipeline('Pune', 2045)
    assert real['output_dir'] != third['output_dir']
    assert pipeline.run_demo_pipeline('Pune', 2045) == real
    source[0].built_probability_stack[-1] = .8
    assert pipeline.run_demo_pipeline('Pune', 2045)['output_dir'] != real['output_dir']
    assert calls == [1, 4, 4, 4, 4]


def test_transition_metrics_distinguish_gain_loss_and_background(tmp_path):
    predicted = tmp_path / 'predicted.npy'
    target = tmp_path / 'target.npy'
    np.save(predicted, [[[0, 0, 1, 1, 0]], [[1, 1, 0, 1, 0]]])
    np.save(target,    [[[0, 0, 1, 1, 0]], [[1, 0, 0, 0, 0]]])
    result = evaluate_change_detection_files(predicted, target)
    assert result['change_detection_accuracy'] == .6
    assert result['gain_precision'] == .5
    assert result['gain_recall'] == 1
    assert result['loss_precision'] == 1
    assert result['loss_recall'] == .5


def test_whole_cities_are_held_out_across_export_years(tmp_path):
    rasterio = pytest.importorskip('rasterio')
    from rasterio.transform import from_origin
    from src.urban_sprawl.gee_tiles import prepare_gee_export_tiles

    inputs = tmp_path / 'exports'
    inputs.mkdir()
    for city, x in [('pune', 70), ('surat', 73)]:
        for year in [2020, 2025]:
            with rasterio.open(inputs / f'{city}_sentinel2_{year}.tif', 'w', driver='GTiff',
                               width=4, height=4, count=5, dtype='uint8',
                               transform=from_origin(x, 20, .01, .01), crs='EPSG:4326') as dataset:
                dataset.descriptions = ('B2', 'B3', 'B4', 'B8', 'dw_label')
                dataset.write(np.full((5, 4, 4), 6, dtype='uint8'))
    out = tmp_path / 'tiles'
    first = prepare_gee_export_tiles(inputs, out, tile_size=2)
    train = {p.name for p in (out / 'train/images').glob('*.npy')}
    val = {p.name for p in (out / 'val/images').glob('*.npy')}
    assert first.train_tiles == first.val_tiles == 8
    assert {v.split('_')[0] for v in train}.isdisjoint(v.split('_')[0] for v in val)
    assert {p.name for p in (out / 'val/masks').glob('*.npy')} == val
    prepare_gee_export_tiles(inputs, out, tile_size=2)
    assert {p.name for p in (out / 'val/images').glob('*.npy')} == val
