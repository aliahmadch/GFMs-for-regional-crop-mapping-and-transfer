// ================================================================
// AlphaEarth (Google Satellite Embedding V1, annual 2020) inputs for the
// foundation-model notebook. SAME AOIs, CRS, scale and fileDimensions as
// gee_export_foundation_model_inputs_v2.js, so every tile lands on exactly the
// same 30 m pixel grid as the matching *_fm_stack_2020* tile. The notebook
// checks this by comparing the label bands pixel by pixel.
//
// Embedding: 64 bands A00..A63, unit-length vectors, native 10 m, one image
// per calendar year (2020 = the whole 2020 season). Each 30 m pixel here is
// the MEAN of the ~3x3 native 10 m embeddings inside it.
//
// Storage: int8 to keep files small. value = round(embedding * 127),
// -128 = no data. Label band: 0 Potatoes, 1 Pasture, 2 Barley, 3 Corn,
// 4 Wheat, -1 ignore (int8 cannot hold 255; the notebook converts it).
// Output per tile: 64 embedding bands + 1 label band = 65 bands.
// File names: PEI_ae_emb_2020-..., NB_A_ae_emb_2020-..., ON_A_ae_emb_2020-... (one per AOIS window)
// ================================================================
var CRS = 'EPSG:3979', SCALE = 30, AE_NODATA = -128;

var peiGeom = ee.FeatureCollection('projects/ee-muhammadmahdibaqir/assets/Prince_Edward_Island').geometry();
var AOIS = {
  // FINAL (from the scan_NB / scan_ON ranking, 2020 ACI, province-masked)
  NB_A: ee.Geometry.Rectangle([-65.55, 45.75, -64.85, 46.25]),   // Moncton-Sussex-Salisbury: pasture + corn only (potato/barley/wheat are scarce in NB)
  NB_B: ee.Geometry.Rectangle([-64.85, 45.75, -64.15, 46.25]),
  ON_A: ee.Geometry.Rectangle([-80.4, 43.9, -79.7, 44.4]),       // all 5 classes, >=97k px each when pooled with ON_B
  ON_B: ee.Geometry.Rectangle([-81.45, 44.15, -80.75, 44.65])
};

var aci = ee.ImageCollection('AAFC/ACI').filter(ee.Filter.calendarRange(2020, 2020, 'year')).first().select('landcover');
var label = aci.remap([177, 122, 133, 147, 140, 145, 146], [0, 1, 2, 3, 4, 4, 4], -1).rename('label');

var EMB = ee.ImageCollection('GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL')
  .filterDate('2020-01-01', '2021-01-01');

function embedding(region) {
  var col = EMB.filterBounds(region);
  var nativeProj = col.first().select(0).projection();       // 10 m UTM of the region
  return col.mosaic()
    .setDefaultProjection(nativeProj)
    .reduceResolution({reducer: ee.Reducer.mean(), maxPixels: 64});   // 10 m -> 30 m mean, evaluated at export scale
}

function exportRegion(region, name) {
  var emb = embedding(region).multiply(127).round().clamp(-127, 127);
  // clip() BEFORE unmask(), as in the fm export: masked pixels get the sentinel
  var img = emb.clip(region).unmask(AE_NODATA)
    .addBands(label.clip(region).unmask(-1))
    .toInt8();
  Export.image.toDrive({
    image: img, description: name + '_ae_emb_2020', folder: 'crop_ae_testAOI_v2',
    region: region, scale: SCALE, crs: CRS, maxPixels: 1e11, fileDimensions: 2048
  });
}
exportRegion(peiGeom, 'PEI');
Object.keys(AOIS).forEach(function (k) { exportRegion(AOIS[k], k); });

// Quick visual check: first three embedding axes as RGB
Map.centerObject(peiGeom, 8);
Map.addLayer(EMB.filterBounds(peiGeom).mosaic(), {bands: ['A01', 'A16', 'A09'], min: -0.3, max: 0.3}, 'AlphaEarth 2020 (3 axes)');
// Run the three tasks, then share the Drive folder 'crop_ae_smallAOI' with the
// service-account email (USE_DRIVE route), or download it and add it as a Kaggle dataset.
