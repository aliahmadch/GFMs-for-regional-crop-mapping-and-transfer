// ================================================================
// Foundation-model inputs (Prithvi-EO-2.0 / TerraMind), v2: NEW TEST AOIs.
// Same bands, season and layout as v1 (6 bands x 4 x 42-day composites + label).
//
// Changes from v1
//  - Test regions come from the AOIS block (output of find_test_regions.py).
//    Each window is exported separately (NB_A, NB_B, ON_A ...). The notebook
//    groups every file starting with NB_ / ON_ into that region automatically.
//  - Wheat label now also includes ACI code 140 (undifferentiated wheat),
//    not only 145 (winter) and 146 (spring).
//  - New Drive folder, so old and new tiles are never mixed.
//
// Use the SAME AOIS block in gee_export_alphaearth_inputs_v2.js, in your
// U-Net/SegFormer export and in the ground-truth point sampler for RF/XGBoost,
// so every tier is tested on the same regions.
// ================================================================
var START_DATE = '2020-05-01', N_STEPS = 4, STEP_DAYS = 42;
var CRS = 'EPSG:3979', SCALE = 30, NODATA = -9999;
var BANDS = ['B2', 'B3', 'B4', 'B8A', 'B11', 'B12'];
var FOLDER = 'crop_fm_testAOI_v2';

var peiGeom = ee.FeatureCollection('projects/ee-muhammadmahdibaqir/assets/Prince_Edward_Island').geometry();
var AOIS = {
  // FINAL (from the scan_NB / scan_ON ranking, 2020 ACI, province-masked)
  NB_A: ee.Geometry.Rectangle([-65.55, 45.75, -64.85, 46.25]),   // Moncton-Sussex-Salisbury: pasture + corn only (potato/barley/wheat are scarce in NB)
  NB_B: ee.Geometry.Rectangle([-64.85, 45.75, -64.15, 46.25]),
  ON_A: ee.Geometry.Rectangle([-80.4, 43.9, -79.7, 44.4]),       // all 5 classes, >=97k px each when pooled with ON_B
  ON_B: ee.Geometry.Rectangle([-81.45, 44.15, -80.75, 44.65])
};

var aci = ee.ImageCollection('AAFC/ACI').filter(ee.Filter.calendarRange(2020, 2020, 'year')).first().select('landcover');
var label = aci.remap([177, 122, 133, 147, 140, 145, 146], [0, 1, 2, 3, 4, 4, 4], 255).rename('label').toFloat();

function maskS2(img) {
  var qa = img.select('QA60');
  var m = qa.bitwiseAnd(1 << 10).eq(0).and(qa.bitwiseAnd(1 << 11).eq(0));
  return img.updateMask(m).select(BANDS).copyProperties(img, ['system:time_start']);
}

function stepStack(region) {
  var start = ee.Date(START_DATE), imgs = [];
  for (var t = 0; t < N_STEPS; t++) {
    var a = start.advance(t * STEP_DAYS, 'day'), b = a.advance(STEP_DAYS, 'day');
    var comp = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterBounds(region)
      .filterDate(a, b).map(maskS2).median();
    imgs.push(comp.rename(BANDS.map(function (n) { return n + '_T' + t; })));
  }
  return ee.Image.cat(imgs).toFloat();
}

function exportRegion(region, name) {
  var img = stepStack(region).clip(region).unmask(NODATA)
              .addBands(label.clip(region).unmask(255));
  Export.image.toDrive({
    image: img, description: name + '_fm_stack_2020', folder: FOLDER,
    region: region, scale: SCALE, crs: CRS, maxPixels: 1e11, fileDimensions: 2048
  });
}

exportRegion(peiGeom, 'PEI');                       // PEI again: the wheat label fix changes it too
Object.keys(AOIS).forEach(function (k) { exportRegion(AOIS[k], k); });
Object.keys(AOIS).forEach(function (k) { Map.addLayer(ee.Image().paint(AOIS[k], 0, 2), {palette: ['red']}, k); });
Map.centerObject(peiGeom, 6);
