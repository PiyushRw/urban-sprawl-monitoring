// Sentinel-2 urban sprawl dataset export for Bengaluru, India.
// Paste into https://code.earthengine.google.com and run the export task.
var city = ee.Geometry.Point([77.5946, 12.9716]).buffer(35000);
var years = ee.List(['2016', '2019', '2022', '2025']);

function s2Collection(start, end) {
  var sr = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
    .filterDate(start, end)
    .filterBounds(city)
    .filter(ee.Filter.lte('CLOUDY_PIXEL_PERCENTAGE', 25))
    .select(['B2', 'B3', 'B4', 'B8', 'B11', 'B12']);

  var toa = ee.ImageCollection('COPERNICUS/S2_HARMONIZED')
    .filterDate(start, end)
    .filterBounds(city)
    .filter(ee.Filter.lte('CLOUDY_PIXEL_PERCENTAGE', 25))
    .select(['B2', 'B3', 'B4', 'B8', 'B11', 'B12']);

  return ee.ImageCollection(ee.Algorithms.If(sr.size().gt(0), sr, toa));
}

function annualComposite(yearLabel) {
  yearLabel = ee.String(yearLabel);
  var year = ee.Number.parse(yearLabel);
  var start = ee.Date.fromYMD(year, 1, 1);
  var end = ee.Date.fromYMD(year, 12, 28).advance(1, 'month');
  var composite = s2Collection(start, end).median().clip(city);

  var ndvi = composite.normalizedDifference(['B8', 'B4']).rename('NDVI');
  var ndbi = composite.normalizedDifference(['B11', 'B8']).rename('NDBI');
  var mndwi = composite.normalizedDifference(['B3', 'B11']).rename('MNDWI');

  var dynamicWorld = ee.ImageCollection('GOOGLE/DYNAMICWORLD/V1')
    .filterDate(start, end)
    .filterBounds(city);
  var dwLabel = dynamicWorld.select('label').mode().rename('dw_label');
  var built = dynamicWorld.select('built').median().rename('dw_built_probability');

  return composite
    .addBands([ndvi, ndbi, mndwi, dwLabel, built])
    .toFloat()
    .set('year', year)
    .set('city', 'Bengaluru')
    .set('system:index', yearLabel);
}

var stack = ee.ImageCollection(years.map(annualComposite));
var image = stack.toBands();

Map.centerObject(city, 10);
Map.addLayer(stack.first(), {bands: ['B4', 'B3', 'B2'], min: 0, max: 3000}, 'Bengaluru RGB');
Map.addLayer(stack.first().select('dw_built_probability'), {min: 0, max: 1, palette: ['000000', 'ff2d2d']}, 'Built probability');
print('Bengaluru Sentinel-2 annual stack', stack);

Export.image.toDrive({
  image: image,
  description: 'bengaluru_sentinel2_urban_sprawl_2016_2025',
  folder: 'urban_sprawl_india_sentinel2',
  region: city,
  scale: 10,
  maxPixels: 1e13
});
