// Google Earth Engine export for Ahmedabad, India.
// Run in https://code.earthengine.google.com after enabling Earth Engine access.
var city = ee.Geometry.Point([72.5714, 23.0225]).buffer(32000);
var years = ee.List(['2016', '2017', '2018', '2019', '2020', '2021', '2022', '2023', '2024', '2025']);

function s2Collection(start, end) {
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
}

function annualComposite(yearLabel) {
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
  return s2.addBands(label).addBands(built).toFloat().set('year', year).set('system:index', yearLabel).set('city', 'Ahmedabad');
}

var stack = ee.ImageCollection(years.map(annualComposite));
print('Ahmedabad annual stack', stack);
Map.centerObject(city, 10);
Map.addLayer(stack.first(), {bands: ['B4', 'B3', 'B2'], min: 0, max: 3000}, 'Sentinel-2 RGB');
Map.addLayer(stack.first().select('built_mask'), {min: 0, max: 1, palette: ['000000', 'ff2d2d']}, 'Built-up mask');

Export.image.toDrive({
  image: stack.toBands(),
  description: 'Ahmedabad_urban_sprawl_stack_2016_2025',
  folder: 'urban_sprawl_india',
  region: city,
  scale: 10,
  maxPixels: 1e13
});
