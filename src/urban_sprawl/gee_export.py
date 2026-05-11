from __future__ import annotations

from .data_catalog import get_city


def earth_engine_export_script(city_name: str, start_year: int, end_year: int) -> str:
    """Return a Google Earth Engine JavaScript export script for one Indian city."""
    city = get_city(city_name)
    years = ", ".join(f"'{year}'" for year in range(start_year, end_year + 1))
    return f"""// Google Earth Engine export for {city.name}, India.
// Run in https://code.earthengine.google.com after enabling Earth Engine access.
var city = ee.Geometry.Point([{city.center_lon}, {city.center_lat}]).buffer({city.buffer_km * 1000});
var years = ee.List([{years}]);

function s2Collection(start, end) {{
  var sr = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
    .filterBounds(city)
    .filterDate(start, end)
    .filter(ee.Filter.lte('CLOUDY_PIXEL_PERCENTAGE', 35))
    .select(['B2', 'B3', 'B4', 'B8', 'B11', 'B12']);

  var toa = ee.ImageCollection('COPERNICUS/S2_HARMONIZED')
    .filterBounds(city)
    .filterDate(start, end)
    .filter(ee.Filter.lte('CLOUDY_PIXEL_PERCENTAGE', 35))
    .select(['B2', 'B3', 'B4', 'B8', 'B11', 'B12']);

  return ee.ImageCollection(ee.Algorithms.If(sr.size().gt(0), sr, toa));
}}

function annualComposite(yearLabel) {{
  yearLabel = ee.String(yearLabel);
  var year = ee.Number.parse(yearLabel);
  var start = ee.Date.fromYMD(year, 1, 1);
  var end = start.advance(1, 'year');

  var s2 = s2Collection(start, end).median().clip(city);

  var dw = ee.ImageCollection('GOOGLE/DYNAMICWORLD/V1')
    .filterBounds(city)
    .filterDate(start, end);

  var label = dw.select('label').mode().rename('dw_label').clip(city);
  var built = dw.select('built').median().gte(0.45).rename('built_mask').clip(city);
  return s2.addBands(label).addBands(built).toFloat().set('year', year).set('system:index', yearLabel).set('city', '{city.name}');
}}

var stack = ee.ImageCollection(years.map(annualComposite));
print('{city.name} annual stack', stack);
Map.centerObject(city, 10);
Map.addLayer(stack.first(), {{bands: ['B4', 'B3', 'B2'], min: 0, max: 3000}}, 'Sentinel-2 RGB');
Map.addLayer(stack.first().select('built_mask'), {{min: 0, max: 1, palette: ['000000', 'ff2d2d']}}, 'Built-up mask');

Export.image.toDrive({{
  image: stack.toBands(),
  description: '{city.name.replace(" ", "_")}_urban_sprawl_stack_{start_year}_{end_year}',
  folder: 'urban_sprawl_india',
  region: city,
  scale: 10,
  maxPixels: 1e13
}});
"""
