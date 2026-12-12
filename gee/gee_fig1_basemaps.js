// ================================================================
// Fig. 1 basemaps (study-area figure), Mahdi paper#03
// Exports to Google Drive (folder fig1_mahdi03):
//   1. Sentinel-2 L2A true colour, 1 Jul - 31 Aug 2020 median, cloud-masked,
//      for panel (b) PEI + NB and panel (c) Ontario (8-bit RGB, linear 0-3000).
//   2. MODIS MCD43A4 true colour, same period, for overview panel (a).
//   3. Province/state boundaries (FAO GAUL level 1) for the figure extent.
//   4. The four test windows and the PEI training-region outline, as GeoJSON.
// Test-window coordinates are copied unchanged from gee_export_*_v2.js.
// ================================================================
var WIN = {
  NB_A: [-65.55, 45.75, -64.85, 46.25],
  NB_B: [-64.85, 45.75, -64.15, 46.25],
  ON_A: [-80.40, 43.90, -79.70, 44.40],
  ON_B: [-81.45, 44.15, -80.75, 44.65]
};
var EXT = {
  a: ee.Geometry.Rectangle([-84.5, 41.3, -58.8, 49.6], null, false),
  b: ee.Geometry.Rectangle([-66.7, 45.15, -61.1, 47.65], null, false),
  c: ee.Geometry.Rectangle([-82.2, 43.25, -79.1, 45.25], null, false)
};
var START = '2020-07-01', END = '2020-09-01';
var CRS = 'EPSG:3979';   // Canada Atlas Lambert, same CRS as the model inputs

// --- Sentinel-2: cloud probability + SCL masking, then median ---------
function s2rgb(region) {
  var sr = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
    .filterBounds(region).filterDate(START, END)
    .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 60));
  var cp = ee.ImageCollection('COPERNICUS/S2_CLOUD_PROBABILITY')
    .filterBounds(region).filterDate(START, END);
  var joined = ee.ImageCollection(ee.Join.saveFirst('cp').apply({
    primary: sr, secondary: cp,
    condition: ee.Filter.equals({leftField: 'system:index', rightField: 'system:index'})
  }));
  var masked = joined.map(function (img) {
    var prob = ee.Image(img.get('cp')).select('probability');
    var scl = img.select('SCL');
    var bad = scl.eq(3).or(scl.eq(8)).or(scl.eq(9)).or(scl.eq(10)).or(scl.eq(11));
    return img.updateMask(prob.lt(30).and(bad.not())).select(['B4', 'B3', 'B2']);
  });
  return masked.median().visualize({bands: ['B4', 'B3', 'B2'], min: 0, max: 3000});
}

// --- MODIS overview -------------------------------------------------
var modis = ee.ImageCollection('MODIS/061/MCD43A4').filterDate(START, END)
  .select(['Nadir_Reflectance_Band1', 'Nadir_Reflectance_Band4', 'Nadir_Reflectance_Band3'])
  .median().visualize({min: 0, max: 3000});

var s2b = s2rgb(EXT.b), s2c = s2rgb(EXT.c);

// --- Vectors ----------------------------------------------------------
var gaul = ee.FeatureCollection('FAO/GAUL/2015/level1')
  .filter(ee.Filter.inList('ADM0_NAME', ['Canada', 'United States of America']));
var winFC = ee.FeatureCollection(Object.keys(WIN).map(function (k) {
  return ee.Feature(ee.Geometry.Rectangle(WIN[k], null, false), {name: k});
}));

// --- Preview on the map ------------------------------------------------
Map.addLayer(modis, {}, 'MODIS overview (a)', false);
Map.addLayer(s2b, {}, 'S2 2020 panel (b)');
Map.addLayer(s2c, {}, 'S2 2020 panel (c)');
Map.addLayer(ee.Image().paint(winFC, 0, 2), {palette: ['white']}, 'Test windows');
Map.setCenter(-72.5, 45.5, 5);

// --- Exports to Google Drive (folder: fig1_mahdi03) -------------------
// Start each task in the Tasks tab. Rasters are 8-bit RGB GeoTIFFs in EPSG:3979.
var FOLDER = 'fig1_mahdi03';
function expImg(img, name, region, scale) {
  Export.image.toDrive({image: img, description: name, fileNamePrefix: name, folder: FOLDER,
    region: region, scale: scale, crs: CRS, maxPixels: 1e10, fileFormat: 'GeoTIFF'});
}
expImg(modis, 'fig1_a_modis_2020', EXT.a, 1000);
expImg(s2b, 'fig1_b_s2_2020', EXT.b, 60);
expImg(s2c, 'fig1_c_s2_2020', EXT.c, 60);
function expFC(fc, name) {
  Export.table.toDrive({collection: fc, description: name, fileNamePrefix: name, folder: FOLDER, fileFormat: 'GeoJSON'});
}
// GAUL polygons are too large to encode whole ("Encoded string is too large"),
// so clip to a 1-degree-padded figure extent and simplify with a 50 m tolerance
// (well below one pixel of panels b/c at 190 mm print width).
var CLIP = ee.Geometry.Rectangle([-85.5, 40.3, -57.8, 50.6], null, false);
var adm = gaul.filterBounds(EXT.a).select(['ADM0_NAME', 'ADM1_NAME']).map(function (f) {
  return f.setGeometry(f.geometry().intersection(CLIP, 10).simplify(50));
});
expFC(adm, 'fig1_adm');
expFC(winFC, 'fig1_windows');
// PEI training region exactly as used for the model inputs (Mahdi's asset)
expFC(ee.FeatureCollection('projects/ee-muhammadmahdibaqir/assets/Prince_Edward_Island'), 'fig1_pei_training');
